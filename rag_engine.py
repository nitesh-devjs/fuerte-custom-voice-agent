"""Pure-Python self-hosted RAG retriever (BM25 + keyword boost).

Zero external embedding APIs required — instant (<2ms) on CPU or GPU.
Can be swapped/upgraded to ChromaDB/Qdrant + bge-m3 embeddings on GPU servers.
"""

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List

STOPWORDS = {
    "the", "is", "are", "a", "an", "of", "to", "in", "for", "and", "or", "on", "at",
    "with", "what", "which", "who", "where", "how", "can", "you", "your", "me", "my",
    "we", "us", "our", "do", "does", "tell", "about", "please", "give", "ka", "ki",
    "ke", "hai", "hain", "kya", "mein", "me", "batao", "bataiye", "aap", "aapka", "aapki",
    "hindi", "english", "gujarati", "baat", "karo", "kaise", "banate", "one", "quick", "fact",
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


class LocalRAGEngine:
    def __init__(self, kb_path: Path):
        self.kb_path = Path(kb_path)
        self.docs: List[Dict] = []
        self.doc_tokens: List[Counter] = []
        self.doc_lens: List[int] = []
        self.avgdl: float = 1.0
        self.idf: Dict[str, float] = {}
        self.reload()

    def reload(self) -> int:
        if not self.kb_path.exists():
            self.docs = []
            return 0
        self.docs = json.loads(self.kb_path.read_text(encoding="utf-8"))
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

    def retrieve(self, query: str, top_k: int = 3, min_score: float = 2.2) -> List[Dict]:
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
                kw_l = kw.lower()
                if kw_l and re.search(rf"\b{re.escape(kw_l)}\b", q_raw):
                    score += 3.5 if " " in kw_l else 2.2

            if score >= min_score:
                scored.append((score, doc))

        # Pin broad company services / products overview chunks at #1 when caller asks broadly!
        is_specific_srv = re.search(
            r"\b(seo|ads|adwords|ppc|meta|facebook|instagram|website|wordpress|laravel|php|shopify|"
            r"mobile app|android|ios|flutter|react native|packaging|food cart|store design|t-shirt|"
            r"gst|itr|trademark|cibil|dsc|accounting|legal|court|tax)\b",
            q_raw,
        )
        by_id = {d["id"]: d for d in self.docs}
        pinned: List[Dict] = []
        if re.search(r"\b(service|services|servicing|offerings|kya kya|what do you do|provide)\b", q_raw) and not is_specific_srv:
            if "services_overview" in by_id and not any(d["id"] == "services_overview" for _, d in scored):
                scored.insert(0, (99.0, by_id["services_overview"]))
            elif "services_overview" in by_id:
                scored = [(99.0 if d["id"] == "services_overview" else sc, d) for sc, d in scored]

        is_specific_prod = re.search(
            r"\b(billing|sphere|pos|fd crm|botlens|aapka care|aapka parking|faidepro|imf|imagedoor|digital card|"
            r"product packaging|food cart|store design|branding|logo|flyer)\b",
            q_raw,
        )
        if re.search(r"\b(product|products|saas|tools)\b", q_raw) and not is_specific_prod and "products_overview" in by_id:
            scored = [(sc, d) for sc, d in scored if d["id"] != "products_overview"]
            scored.insert(0, (99.0, by_id["products_overview"]))

        scored.sort(key=lambda x: x[0], reverse=True)
        _ = pinned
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
