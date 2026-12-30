"""Natural Neural Indian Voice TTS Layer (English + Hindi) — Zero Paid API Keys.

Priority order:
1. SELF_HOSTED_TTS_URL (100% independent Kokoro-82M / Piper running on Colab Free T4 or company GPU)
2. edge-tts free neural fallback (en-IN-NeerjaExpressiveNeural / hi-IN-SwaraNeural) — runs on CPU / Render Free
"""

import asyncio
import hashlib
import io
import json
import tempfile
import urllib.error
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import AsyncIterator, Dict, Optional, Tuple

import config

try:
    import edge_tts  # type: ignore

    _HAS_EDGE_TTS = True
except ImportError:
    edge_tts = None
    _HAS_EDGE_TTS = False

_MAX_CACHE = 150
_AUDIO_CACHE: "OrderedDict[str, Tuple[bytes, str, str]]" = OrderedDict()
_AUDIO_BY_ID: "OrderedDict[str, Tuple[bytes, str]]" = OrderedDict()
_DISK_CACHE_DIR = Path(tempfile.gettempdir()) / "fuerte_tts_cache"
_DISK_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def tts_capabilities() -> Dict:
    cf_tts = bool(config.CF_TTS_ENABLED and config.CF_ACCOUNT_ID and config.CF_API_TOKEN)
    return {
        "self_hosted_gpu_tts_configured": bool(config.SELF_HOSTED_TTS_URL),
        "self_hosted_tts_url_set": bool(config.SELF_HOSTED_TTS_URL),
        "cloudflare_aura_ready": cf_tts,
        "cf_tts_model": config.CF_TTS_MODEL,
        "cf_tts_speaker": config.CF_TTS_SPEAKER,
        "edge_tts_installed": _HAS_EDGE_TTS,
        "voice_en": config.EDGE_TTS_VOICE_EN,
        "voice_hi": config.EDGE_TTS_VOICE_HI,
        "active_mode": (
            "self_hosted_gpu_tts"
            if config.SELF_HOSTED_TTS_URL
            else ("cloudflare_aura_plus_edge_hi" if cf_tts else ("edge_tts_neural_cpu" if _HAS_EDGE_TTS else "browser_speech_fallback"))
        ),
    }


def _cache_get(key: str) -> Optional[Tuple[bytes, str, str]]:
    val = _AUDIO_CACHE.get(key)
    if val is not None:
        _AUDIO_CACHE.move_to_end(key)
    return val


def _cache_set(key: str, val: Tuple[bytes, str, str]) -> None:
    _AUDIO_CACHE[key] = val
    _AUDIO_CACHE.move_to_end(key)
    while len(_AUDIO_CACHE) > _MAX_CACHE:
        _AUDIO_CACHE.popitem(last=False)


def store_audio_token(text: str, language: str, audio: bytes, media_type: str = "audio/mpeg") -> str:
    """Store synthesized MP3 under a short 16-char ID in RAM + /tmp for clean `/api/tts-cache/{token}.mp3` URLs."""
    lang = "hi" if language == "hi" else "en"
    token = hashlib.sha256(f"{lang}|{text}".encode("utf-8")).hexdigest()[:16]
    _AUDIO_BY_ID[token] = (audio, media_type)
    _AUDIO_BY_ID.move_to_end(token)
    while len(_AUDIO_BY_ID) > _MAX_CACHE * 2:
        _AUDIO_BY_ID.popitem(last=False)
    try:
        (_DISK_CACHE_DIR / f"{token}.mp3").write_bytes(audio)
    except OSError:
        pass
    return token


def get_audio_token(token: str) -> Optional[Tuple[bytes, str]]:
    clean = "".join(ch for ch in (token or "") if ch in "0123456789abcdef")[:16]
    if not clean:
        return None
    val = _AUDIO_BY_ID.get(clean)
    if val is not None:
        _AUDIO_BY_ID.move_to_end(clean)
        return val
    disk = _DISK_CACHE_DIR / f"{clean}.mp3"
    if disk.exists():
        try:
            data = disk.read_bytes()
            if data:
                _AUDIO_BY_ID[clean] = (data, "audio/mpeg")
                return data, "audio/mpeg"
        except OSError:
            pass
    return None


def _fetch_cloudflare_aura_tts(text: str, language: str) -> Optional[Tuple[bytes, str]]:
    """Optional Aura-1 voice (disabled by default to preserve Indian Riya Neerja/Swara voice)."""
    if language == "hi" or not (config.CF_TTS_ENABLED and config.CF_ACCOUNT_ID and config.CF_API_TOKEN and config.CF_TTS_MODEL):
        return None
    url = f"https://api.cloudflare.com/client/v4/accounts/{config.CF_ACCOUNT_ID}/ai/run/{config.CF_TTS_MODEL}"
    payload = json.dumps({"text": text, "speaker": config.CF_TTS_SPEAKER or "luna"}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {config.CF_API_TOKEN}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            audio = resp.read()
            ctype = resp.headers.get("Content-Type", "audio/mpeg")
            if audio and len(audio) > 500:
                return audio, ctype
    except (urllib.error.URLError, TimeoutError, OSError):
        return None
    return None


def _fetch_self_hosted_tts(text: str, language: str) -> Optional[Tuple[bytes, str]]:
    if not config.SELF_HOSTED_TTS_URL:
        return None
    payload = json.dumps({"text": text, "lang": "hi" if language == "hi" else "en"}).encode("utf-8")
    req = urllib.request.Request(
        f"{config.SELF_HOSTED_TTS_URL}/tts",
        data=payload,
        headers={
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {config.SELF_HOSTED_TTS_API_KEY}"} if config.SELF_HOSTED_TTS_API_KEY else {}),
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            audio = resp.read()
            ctype = resp.headers.get("Content-Type", "audio/wav")
            if audio and len(audio) > 100:
                return audio, ctype
    except (urllib.error.URLError, TimeoutError, OSError):
        return None
    return None


async def _synthesize_edge_tts(text: str, language: str) -> Optional[bytes]:
    if not _HAS_EDGE_TTS or edge_tts is None:
        return None
    # Keep Riya's exact Indian female persona on retries (never switch to male Madhur or US Aria mid-call!)
    voices = (
        [config.EDGE_TTS_VOICE_HI, "hi-IN-SwaraNeural", config.EDGE_TTS_VOICE_HI]
        if language == "hi"
        else [config.EDGE_TTS_VOICE_EN, "en-IN-NeerjaNeural", config.EDGE_TTS_VOICE_EN]
    )
    for idx, voice in enumerate(voices):
        if not voice:
            continue
        try:
            async def _fetch_once(v: str) -> bytes:
                buf = io.BytesIO()
                comm = edge_tts.Communicate(text=text, voice=v, rate="+12%")
                async for chunk in comm.stream():
                    if chunk.get("type") == "audio" and chunk.get("data"):
                        buf.write(chunk["data"])
                return buf.getvalue()

            data = await asyncio.wait_for(_fetch_once(voice), timeout=7.5)
            if data and len(data) > 200:
                return data
        except Exception:
            if idx < len(voices) - 1:
                await asyncio.sleep(0.15)
            continue
    return None


async def stream_neural_audio(text: str, language: str = "en") -> Tuple[Optional[AsyncIterator[bytes]], str, str]:
    """Stream neural MP3 chunks immediately as they arrive (cuts perceived latency ~3-4x!)."""
    clean = (text or "").strip()
    if not clean:
        return None, "", "empty"
    if len(clean) > 600:
        clean = clean[:600]
    lang = "hi" if language == "hi" else "en"
    ckey = hashlib.sha256(f"{config.SELF_HOSTED_TTS_URL}|{lang}|{clean}".encode("utf-8")).hexdigest()[:24]

    hit = _cache_get(ckey)
    if hit:
        cached_bytes, ctype, eng = hit

        async def _yield_cached() -> AsyncIterator[bytes]:
            yield cached_bytes

        return _yield_cached(), ctype, f"{eng}_cached"

    # Prefer self-hosted GPU TTS when configured (non-streaming WAV, already fast on GPU)
    if config.SELF_HOSTED_TTS_URL:
        res = await asyncio.to_thread(_fetch_self_hosted_tts, clean, lang)
        if res:
            audio, ctype = res
            _cache_set(ckey, (audio, ctype, "self_hosted_gpu_tts"))

            async def _yield_gpu() -> AsyncIterator[bytes]:
                yield audio

            return _yield_gpu(), ctype, "self_hosted_gpu_tts"

    # 2. Optional Cloudflare Aura-1 English neural voice (only if CF_TTS_ENABLED=true)
    if lang == "en" and config.CF_TTS_ENABLED and config.CF_ACCOUNT_ID and config.CF_API_TOKEN:
        res = await asyncio.to_thread(_fetch_cloudflare_aura_tts, clean, lang)
        if res:
            audio, ctype = res
            _cache_set(ckey, (audio, ctype, "cloudflare_aura"))

            async def _yield_cf() -> AsyncIterator[bytes]:
                yield audio

            return _yield_cf(), ctype, "cloudflare_aura"

    if not _HAS_EDGE_TTS or edge_tts is None:
        return None, "", "unavailable"

    voice = config.EDGE_TTS_VOICE_HI if lang == "hi" else config.EDGE_TTS_VOICE_EN

    async def _gen_edge() -> AsyncIterator[bytes]:
        buf = bytearray()
        try:
            comm = edge_tts.Communicate(text=clean, voice=voice, rate="+12%")
            async for chunk in comm.stream():
                if chunk.get("type") == "audio" and chunk.get("data"):
                    data = chunk["data"]
                    buf.extend(data)
                    yield data
            if buf:
                _cache_set(ckey, (bytes(buf), "audio/mpeg", "edge_tts_neural"))
        except Exception:
            if not buf:
                fallback_mp3 = await _synthesize_edge_tts(clean, lang)
                if fallback_mp3:
                    _cache_set(ckey, (fallback_mp3, "audio/mpeg", "edge_tts_neural"))
                    yield fallback_mp3

    return _gen_edge(), "audio/mpeg", "edge_tts_stream"


async def synthesize_neural_audio(text: str, language: str = "en") -> Tuple[Optional[bytes], str, str]:
    """Return (audio_bytes, media_type, engine_label)."""
    clean = (text or "").strip()
    if not clean:
        return None, "", "empty"
    if len(clean) > 900:
        clean = clean[:900]
    lang = "hi" if language == "hi" else "en"
    ckey = hashlib.sha256(f"{config.SELF_HOSTED_TTS_URL}|{lang}|{clean}".encode("utf-8")).hexdigest()[:24]
    hit = _cache_get(ckey)
    if hit:
        return hit[0], hit[1], f"{hit[2]}_cached"

    # 1. Prefer 100% self-hosted GPU TTS (Kokoro-82M / Piper on Colab Free T4 or company GPU)
    if config.SELF_HOSTED_TTS_URL:
        res = await asyncio.to_thread(_fetch_self_hosted_tts, clean, lang)
        if res:
            audio, ctype = res
            _cache_set(ckey, (audio, ctype, "self_hosted_gpu_tts"))
            return audio, ctype, "self_hosted_gpu_tts"

    # 2. Optional Cloudflare Aura-1 English neural voice (only if CF_TTS_ENABLED=true)
    if lang == "en" and config.CF_TTS_ENABLED and config.CF_ACCOUNT_ID and config.CF_API_TOKEN:
        res = await asyncio.to_thread(_fetch_cloudflare_aura_tts, clean, lang)
        if res:
            audio, ctype = res
            _cache_set(ckey, (audio, ctype, "cloudflare_aura"))
            return audio, ctype, "cloudflare_aura"

    # 3. Instant zero-GPU neural Indian voice fallback (no API key, no Gemini/Groq/OpenAI)
    mp3 = await _synthesize_edge_tts(clean, lang)
    if mp3:
        _cache_set(ckey, (mp3, "audio/mpeg", "edge_tts_neural"))
        return mp3, "audio/mpeg", "edge_tts_neural"

    return None, "", "unavailable"


FILLER_PHRASES: Dict[str, Tuple[str, str]] = {
    "en": ("One moment please.", "Still checking, just a second."),
    "hi": ("एक मिनट रुकिए।", "बस एक सेकंड और।"),
}


def get_cached_audio_token(text: str, language: str = "en") -> Optional[str]:
    """Return existing short token immediately (0ms) if already synthesized in RAM or /tmp."""
    lang = "hi" if language == "hi" else "en"
    token = hashlib.sha256(f"{lang}|{text}".encode("utf-8")).hexdigest()[:16]
    return token if get_audio_token(token) is not None else None


async def prewarm_phrase(text: str, language: str = "en") -> None:
    """Pre-synthesize and cache common phrases (plus short MP3 token) for instant 0ms playback."""
    try:
        audio, media_type, _eng = await synthesize_neural_audio(text, language)
        if audio:
            store_audio_token(text, language, audio, media_type or "audio/mpeg")
    except Exception:
        pass


async def prewarm_common_phrases() -> None:
    """Pre-synthesize EN + HI Riya fillers, greetings, hangup & FAQ phrases so Twilio playback is ~0ms."""
    phrases = [
        (FILLER_PHRASES["en"][0], "en"),
        (FILLER_PHRASES["en"][1], "en"),
        (FILLER_PHRASES["hi"][0], "hi"),
        (FILLER_PHRASES["hi"][1], "hi"),
        ("Thank you for speaking with Fuerte Developers. Have a great day!", "en"),
        ("Fuerte Developers से बात करने के लिए धन्यवाद। आपका दिन शुभ हो!", "hi"),
        ("Yes, I'm listening. Please go ahead.", "en"),
        ("जी, मैं सुन रही हूँ, बताइए?", "hi"),
        ("Sorry, your voice wasn't clear. Could you please repeat your question?", "en"),
        ("माफ़ कीजिए, आपकी आवाज़ साफ़ नहीं आई। कृपया अपना सवाल एक बार फिर दोहराइए।", "hi"),
        ("Hello Rahul Sharma, this is Riya from Fuerte Developers calling about Billing Sphere POS. How can I help you today?", "en"),
        ("Yes, I can hear you clearly! Go ahead — how can I help you today?", "en"),
        ("Thank you for speaking with Fuerte Developers! Have a great day!", "en"),
        ("Our Meta Ads management package is ₹5,000 for 1 month (₹20k ad spend scope) or ₹15,000 for 3 months.", "en"),
        ("Meta Ads मैनेजमेंट पैकेज ₹5,000 (1 महीना, ₹20k एड बजट स्कोप) या ₹15,000 (3 महीने) है।", "hi"),
        ("Our Google AdWords management package is ₹10,000 for 1 month or ₹30,000 for 3 months.", "en"),
        ("Google AdWords मैनेजमेंट पैकेज ₹10,000 (1 महीना) या ₹30,000 (3 महीने) है।", "hi"),
    ]
    try:
        from llm_engine import FAST_FAQ_REPLIES
        for entry in FAST_FAQ_REPLIES.values():
            if entry.get("en"):
                phrases.append((entry["en"], "en"))
            if entry.get("hi"):
                phrases.append((entry["hi"], "hi"))
    except Exception:
        pass
    for txt, lang in phrases:
        await prewarm_phrase(txt, lang)
