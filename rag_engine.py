"""Pure-Python self-hosted RAG retriever (BM25 + keyword boost + runtime SQLite KB docs).

Zero external embedding APIs required — instant (<2ms) on CPU or GPU.
Supports dynamic admin-added text chunks and SSRF-guarded website URL indexing
(matching Ravan.ai's Knowledge Base capabilities without redeploys).
"""

import html
import ipaddress
import json
import math
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List, Optional

STOPWORDS = {
    "the", "is", "are", "a", "an", "of", "to", "in", "for", "and", "or", "on", "at",
    "with", "what", "which", "who", "where", "how", "can", "you", "your", "me", "my",
    "we", "us", "our", "do", "does", "tell", "about", "please", "give", "ka", "ki",
    "ke", "hai", "hain", "kya", "mein", "me", "batao", "bataiye", "aap", "aapka", "aapki",
    "hindi", "english", "gujarati", "baat", "karo", "kaise", "banate", "one", "quick", "fact",
    "this", "that", "these", "those", "it", "its", "am", "was", "were", "will", "would",
    "could", "should", "have", "has", "had", "be", "been", "from", "by", "as", "if",
    "explain", "detail", "details", "describe", "define", "meaning", "yesterday", "won", "joke", "story", "write",
}


def _stem(tok: str) -> str:
    """Lightweight English/Hinglish suffix normalizer so 'servicing' matches 'services'/'service'."""
    if len(tok) <= 4 or re.search(r"[\u0900-\u097f]", tok):
        return tok
    for suf in ("ations", "ation", "ments", "ment", "ings", "ing", "ies", "ers", "ed", "es", "s"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 4:
            return tok[: -len(suf)]
    if tok.endswith("e") and len(tok) >= 5:
        return tok[:-1]
    return tok


def tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9\u0900-\u097f]+", (text or "").lower())
    return [_stem(t) for t in tokens if len(t) > 1 and t not in STOPWORDS]


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self._parts: List[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg", "head"}:
            self._skip = True

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg", "head"}:
            self._skip = False

    def handle_data(self, data: str) -> None:
        if not self._skip:
            txt = data.strip()
            if txt:
                self._parts.append(txt)

    def get_text(self) -> str:
        return re.sub(r"\s+", " ", html.unescape(" ".join(self._parts))).strip()


def is_safe_public_url(url: str) -> bool:
    """SSRF guard blocking loopback, link-local, private RFC1918, and non-HTTP(S) URLs."""
    try:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return False
        host = parsed.hostname.lower()
        if host in {"localhost", "127.0.0.1", "0.0.0.0", "::1"} or host.endswith(".local"):
            return False
        infos = socket.getaddrinfo(host, None)
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved:
                return False
        return True
    except Exception:
        return False


def fetch_url_text(url: str, max_chars: int = 2400) -> Dict:
    """Safely fetch a public webpage and extract clean text for live KB indexing."""
    clean_url = (url or "").strip()
    if not is_safe_public_url(clean_url):
        return {"ok": False, "error": "URL rejected (must be a public http/https address)."}
    req = urllib.request.Request(clean_url, headers={"User-Agent": "FuerteVoiceKBIndexer/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read(350_000).decode("utf-8", errors="ignore")
        title_m = re.search(r"<title[^>]*>(.*?)</title>", raw, re.IGNORECASE | re.DOTALL)
        title = re.sub(r"\s+", " ", html.unescape(title_m.group(1))).strip()[:120] if title_m else clean_url
        parser = _HTMLTextExtractor()
        parser.feed(raw)
        text = parser.get_text()[:max_chars]
        if len(text) < 40:
            return {"ok": False, "error": "Page returned too little readable text."}
        return {"ok": True, "title": title, "content": text, "url": clean_url}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:200]}


class LocalRAGEngine:
    def __init__(self, kb_path: Path):
        self.kb_path = Path(kb_path)
        self.base_docs: List[Dict] = []
        self.extra_docs: List[Dict] = []
        self.docs: List[Dict] = []
        self.doc_tokens: List[Counter] = []
        self.doc_lens: List[int] = []
        self.avgdl: float = 1.0
        self.idf: Dict[str, float] = {}
        self.reload()

    def _rebuild_index(self) -> int:
        # Extra runtime docs override same id or append cleanly
        seen_ids = set()
        merged: List[Dict] = []
        for doc in self.extra_docs + self.base_docs:
            did = doc.get("id")
            if did and did in seen_ids:
                continue
            if did:
                seen_ids.add(did)
            merged.append(doc)
        self.docs = merged
        self.doc_tokens = []
        self.doc_lens = []
        df: Counter = Counter()

        for doc in self.docs:
            combined = " ".join([
                doc.get("title", ""),
                " ".join(doc.get("keywords", [])),
                doc.get("content_en", ""),
                doc.get("content_hi", ""),
            ])
            toks = tokenize(combined)
            counts = Counter(toks)
            self.doc_tokens.append(counts)
            self.doc_lens.append(max(len(toks), 1))
            for tok in counts.keys():
                df[tok] += 1

        n = max(len(self.docs), 1)
        self.avgdl = sum(self.doc_lens) / n
        self.idf = {tok: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for tok, freq in df.items()}
        return len(self.docs)

    def reload(self, extra_docs: Optional[List[Dict]] = None) -> int:
        if extra_docs is not None:
            self.extra_docs = list(extra_docs)
        if not self.kb_path.exists():
            self.base_docs = []
        else:
            self.base_docs = json.loads(self.kb_path.read_text(encoding="utf-8"))
        return self._rebuild_index()

    def sync_extra_docs(self, extra_docs: List[Dict]) -> int:
        self.extra_docs = list(extra_docs or [])
        return self._rebuild_index()

    def retrieve(self, query: str, top_k: int = 3, min_score: float = 3.2) -> List[Dict]:
        q_raw = (query or "").lower().strip()
        q_tokens = tokenize(q_raw)
        if not q_tokens and not q_raw:
            return []

        k1, b = 1.5, 0.75
        scored = []
        for idx, doc in enumerate(self.docs):
            counts = self.doc_tokens[idx]
            dl = self.doc_lens[idx]
            score = 0.0
            for qt in q_tokens:
                if qt not in counts:
                    continue
                tf = counts[qt]
                denom = tf + k1 * (1 - b + b * dl / self.avgdl)
                score += self.idf.get(qt, 0.5) * ((tf * (k1 + 1)) / denom)

            # Explicit keyword phrase boost with word boundaries (so 'ui' never matches 'quick' and 'ai' never matches 'chai'!)
            for kw in doc.get("keywords", []):
                kw_l = kw.lower().strip()
                if kw_l and re.search(rf"\b{re.escape(kw_l)}\b", q_raw):
                    score += 3.5 if " " in kw_l else 2.2

            if score >= min_score:
                scored.append((score, doc))

        by_id = {d["id"]: d for d in self.docs}

        # Pin broad company services / products overview chunks at #1 when caller asks broadly
        is_specific_srv = re.search(
            r"\b(seo|ads|adwords|ppc|meta|facebook|instagram|website|wordpress|laravel|php|shopify|"
            r"mobile app|android|ios|flutter|react native|packaging|food cart|store design|t-shirt|"
            r"gst|itr|trademark|cibil|dsc|accounting|legal|court|tax|smm|silver|gold)\b",
            q_raw,
        )
        if re.search(r"\b(service|services|servicing|offerings|kya kya|what do you do|provide)\b", q_raw) and not is_specific_srv:
            if "services_overview" in by_id and not any(d["id"] == "services_overview" for _, d in scored):
                scored.insert(0, (99.0, by_id["services_overview"]))
            elif "services_overview" in by_id:
                scored = [(99.0 if d["id"] == "services_overview" else sc, d) for sc, d in scored]

        is_specific_prod = re.search(
            r"\b(billing|sphere|pos|fd crm|botlens|aapka care|aapka parking|faidepro|imf|imagedoor|digital card|"
            r"product packaging|food cart|store design|branding|logo|flyer|ai voice|calling agent)\b",
            q_raw,
        )
        if re.search(r"\b(product|products|saas|tools)\b", q_raw) and not is_specific_prod and "products_overview" in by_id:
            scored = [(sc, d) for sc, d in scored if d["id"] != "products_overview"]
            scored.insert(0, (99.0, by_id["products_overview"]))

        # Pin published packages when asking about SMM/Meta/Google Ads/FAIDEPRO/Digital Card cost
        if re.search(r"\b(smm|social media|meta ads|facebook ads|google ads|adwords|silver plan|gold plan|package|packages|plans)\b", q_raw) and re.search(r"\b(price|pricing|cost|plan|package|packages|kitna|rate|fee|monthly)\b", q_raw):
            if "packages_pricing" in by_id:
                scored = [(sc, d) for sc, d in scored if d["id"] != "packages_pricing"]
                scored.insert(0, (99.0, by_id["packages_pricing"]))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "id": doc["id"],
                "category": doc.get("category", ""),
                "title": doc.get("title", ""),
                "score": round(score, 3),
                "content_en": doc.get("content_en", ""),
                "content_hi": doc.get("content_hi", ""),
            }
            for score, doc in scored[:top_k]
        ]

    def format_context(self, query: str, top_k: int = 3) -> str:
        hits = self.retrieve(query, top_k=top_k)
        if not hits:
            return ""
        return "\n".join(f"- {h['title']}: {h['content_en']}" for h in hits)
