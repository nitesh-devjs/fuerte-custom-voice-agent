"""Twilio Telephony Bridge for Fuerte Self-Hosted Voice AI Agent.

Connects Twilio calls directly to our self-hosted open-source AI engine
(RAG + local Ollama/vLLM Qwen2.5 or 24/7 Cloudflare open-weight + Faster-Whisper/Piper on GPU).
ZERO Gemini, ZERO Groq, ZERO OpenAI, ZERO Ravan APIs!

Features:
1. `gather` (default — works on Twilio Free Trial & Paid accounts, `speechModel="phone_call"`)
2. `stream` (bidirectional <Connect><Stream> 8kHz mu-law — for Paid Twilio + GPU server)
3. Multi-From Trial fallback (comma-separated TWILIO_PHONE_NUMBER + TWILIO_FROM_MAP JSON)
4. Live human transfer via `<Dial>` (`build_transfer_twiml`)
5. Optional call recording callback (`RecordingStatusCallback`)
"""

import asyncio
import base64
import html
import json
import struct
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, List, Tuple

import config
from asterisk_bridge import downsample_16k_to_8k_pcm16, upsample_8k_to_16k_pcm16

# ── ITU-T G.711 mu-law <-> PCM16 codec (for Twilio <Connect><Stream>) ──
_MULAW_DECODE = [0] * 256
for _i in range(256):
    _mu = (~_i) & 0xFF
    _sign = _mu & 0x80
    _exp = (_mu >> 4) & 0x07
    _mant = _mu & 0x0F
    _s = ((_mant << 3) + 0x84) << _exp
    _s -= 0x84
    _MULAW_DECODE[_i] = -_s if _sign else _s

_SEG_END = (0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF, 0x1FFF, 0x3FFF, 0x7FFF)


def mulaw_to_pcm16(mulaw_bytes: bytes) -> bytes:
    samples = [_MULAW_DECODE[b] for b in mulaw_bytes]
    return struct.pack(f"<{len(samples)}h", *samples) if samples else b""


def pcm16_to_mulaw(pcm_bytes: bytes) -> bytes:
    count = len(pcm_bytes) // 2
    if count == 0:
        return b""
    samples = struct.unpack(f"<{count}h", pcm_bytes[: count * 2])
    out = bytearray(count)
    for idx, sample in enumerate(samples):
        if sample < 0:
            pcm = -sample
            mask = 0x7F
        else:
            pcm = sample
            mask = 0xFF
        if pcm > 32635:
            pcm = 32635
        pcm += 0x84
        seg = 8
        for s_i, end in enumerate(_SEG_END):
            if pcm <= end:
                seg = s_i
                break
        if seg >= 8:
            out[idx] = (0x7F ^ mask) & 0xFF
        else:
            uval = (seg << 4) | ((pcm >> (seg + 3)) & 0x0F)
            out[idx] = (uval ^ mask) & 0xFF
    return bytes(out)


TWILIO_SPEECH_HINTS = (
    "Fuerte Developers, Fuerte, Aditya Prakash, Pooja Gangwani, founder, CEO, services, products, packages, "
    "pricing, SMM, Silver Plan, Gold Plan, Meta Ads, Google AdWords, Billing Sphere, FD CRM, FAIDEPRO, "
    "BOTLens, Aapka Care, Aapka Parking, ERP, GST, ITR, Trademark, Rajkot, Gurugram, Dubai, Canada, "
    "SEO, website, mobile app, branding, book a demo, callback, transfer, Hindi, English, branch, contact"
)


def _xml(text: str) -> str:
    return html.escape(str(text or ""), quote=True)


def _voice_attrs(language: str) -> str:
    if language == "hi":
        return 'voice="Google.hi-IN-Chirp3-HD-Aoede" language="hi-IN"'
    return 'voice="Google.en-IN-Chirp3-HD-Aoede" language="en-IN"'


def build_gather_twiml(say_text: str, action_url: str, language: str = "en", next_silence: int = 1, play_url: str = "") -> str:
    gather_lang = "hi-IN" if language == "hi" else "en-IN"
    if play_url:
        prompt_block = f'\n    <Play>{_xml(play_url)}</Play>'
    elif say_text:
        prompt_block = f'\n    <Say {_voice_attrs(language)}>{_xml(say_text)}</Say>'
    else:
        prompt_block = ""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<Response>\n"
        f'  <Gather input="speech dtmf" numDigits="1" timeout="10" speechTimeout="auto" bargeIn="true" '
        f'profanityFilter="false" language="{gather_lang}" hints="{_xml(TWILIO_SPEECH_HINTS)}" '
        f'action="{_xml(action_url)}" method="POST">'
        f"{prompt_block}\n"
        "  </Gather>\n"
        f'  <Redirect method="POST">{_xml(action_url + f"?silence={next_silence}")}</Redirect>\n'
        "</Response>"
    )


def build_hangup_twiml(say_text: str, language: str = "en", play_url: str = "") -> str:
    media_block = f'<Play>{_xml(play_url)}</Play>' if play_url else f'<Say {_voice_attrs(language)}>{_xml(say_text)}</Say>'
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<Response>\n"
        f"  {media_block}\n"
        "  <Hangup/>\n"
        "</Response>"
    )


def build_transfer_twiml(say_text: str, transfer_phone: str, language: str = "en", play_url: str = "") -> str:
    """Live human handoff TwiML using Twilio <Dial>."""
    media_block = f'<Play>{_xml(play_url)}</Play>' if play_url else f'<Say {_voice_attrs(language)}>{_xml(say_text)}</Say>'
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<Response>\n"
        f"  {media_block}\n"
        f'  <Dial timeout="25">{_xml(transfer_phone)}</Dial>\n'
        "</Response>"
    )


def build_redirect_twiml(redirect_url: str, play_url: str = "", pause_sec: int = 1) -> str:
    """Keep Twilio webhook <5s with same-voice pre-warmed filler + immediate <Redirect> poll."""
    media = f"  <Play>{_xml(play_url)}</Play>\n" if play_url else f'  <Pause length="{max(1, int(pause_sec))}"/>\n'
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<Response>\n"
        f"{media}"
        f'  <Redirect method="POST">{_xml(redirect_url)}</Redirect>\n'
        "</Response>"
    )


def build_stream_twiml(wss_url: str, call_id: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<Response>\n"
        "  <Connect>\n"
        f'    <Stream url="{_xml(wss_url)}">\n'
        f'      <Parameter name="call_id" value="{_xml(call_id)}" />\n'
        "    </Stream>\n"
        "  </Connect>\n"
        "</Response>"
    )


def is_twilio_configured() -> bool:
    return bool(config.TWILIO_ACCOUNT_SID and config.TWILIO_AUTH_TOKEN and config.TWILIO_PHONE_NUMBER)


def _get_from_candidates(to_phone: str, explicit_from: str = "") -> List[str]:
    candidates: List[str] = []
    if explicit_from:
        candidates.append(explicit_from.strip())
    if config.TWILIO_FROM_MAP:
        try:
            fmap = json.loads(config.TWILIO_FROM_MAP)
            if isinstance(fmap, dict):
                mapped = fmap.get(to_phone) or fmap.get(to_phone.strip())
                if mapped and mapped not in candidates:
                    candidates.append(str(mapped).strip())
        except ValueError:
            pass
    for part in str(config.TWILIO_PHONE_NUMBER or "").split(","):
        p = part.strip()
        if p and p not in candidates:
            candidates.append(p)
    return candidates


def _post_twilio_form(url: str, form_data: bytes, auth_header: str) -> Tuple[int, Dict]:
    req = urllib.request.Request(
        url,
        data=form_data,
        headers={
            "Authorization": auth_header,
            "Content-Type": "application/x-www-form-urlencoded",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="ignore")
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = {"message": raw[:240]}
        return err.code, parsed
    except Exception as exc:
        return 500, {"message": str(exc)}


def fetch_twilio_call_status(call_sid: str) -> Dict:
    """Read Twilio call status via REST API (used to auto-finalize Trial calls that drop StatusCallback)."""
    if not is_twilio_configured() or not call_sid:
        return {"ok": False}
    url = f"https://api.twilio.com/2010-04-01/Accounts/{config.TWILIO_ACCOUNT_SID}/Calls/{call_sid}.json"
    token_b64 = base64.b64encode(f"{config.TWILIO_ACCOUNT_SID}:{config.TWILIO_AUTH_TOKEN}".encode("utf-8")).decode("ascii")
    req = urllib.request.Request(url, headers={"Authorization": f"Basic {token_b64}"}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            d = json.loads(resp.read().decode("utf-8"))
            return {"ok": True, "status": str(d.get("status") or "").lower(), "duration": int(d.get("duration") or 0)}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def place_twilio_outbound_call(
    to_phone: str,
    twiml_url: str,
    status_callback_url: str = "",
    from_phone: str = "",
    record: bool = False,
    recording_callback_url: str = "",
) -> Dict:
    """Place outbound call via Twilio REST API (auto-retries Trial basic params & multi-From pool on 573002)."""
    if not is_twilio_configured():
        return {"ok": False, "error": "Twilio credentials not set in custom-voice-agent/.env"}

    endpoint = f"https://api.twilio.com/2010-04-01/Accounts/{config.TWILIO_ACCOUNT_SID}/Calls.json"
    token_b64 = base64.b64encode(f"{config.TWILIO_ACCOUNT_SID}:{config.TWILIO_AUTH_TOKEN}".encode("utf-8")).decode("ascii")
    auth_header = f"Basic {token_b64}"

    candidates = _get_from_candidates(to_phone, explicit_from=from_phone)
    last_err: Dict = {"ok": False, "error": "No TWILIO_PHONE_NUMBER configured"}

    for cand_from in candidates:
        full_params = [("To", to_phone), ("From", cand_from), ("Url", twiml_url), ("Timeout", "30")]
        if status_callback_url:
            full_params.extend([
                ("StatusCallback", status_callback_url),
                ("StatusCallbackMethod", "POST"),
                ("StatusCallbackEvent", "completed"),
                ("StatusCallbackEvent", "busy"),
                ("StatusCallbackEvent", "no-answer"),
                ("StatusCallbackEvent", "failed"),
            ])
        if record and recording_callback_url:
            full_params.extend([
                ("Record", "true"),
                ("RecordingStatusCallback", recording_callback_url),
                ("RecordingStatusCallbackMethod", "POST"),
            ])

        code, parsed = _post_twilio_form(endpoint, urllib.parse.urlencode(full_params).encode("utf-8"), auth_header)

        # Twilio Trial accounts reject Timeout / StatusCallback / Record params -> retry basic {To, From, Url}
        msg = str(parsed.get("message") or "")
        if code >= 400 and ("trial accounts have limited" in msg.lower() or "disallowed parameters" in msg.lower()):
            basic = urllib.parse.urlencode({"To": to_phone, "From": cand_from, "Url": twiml_url}).encode("utf-8")
            code, parsed = _post_twilio_form(endpoint, basic, auth_header)
            msg = str(parsed.get("message") or "")

        if 200 <= code < 300 and parsed.get("sid"):
            return {"ok": True, "call_sid": parsed["sid"], "status": parsed.get("status", "queued"), "from": cand_from}

        last_err = {"ok": False, "error": msg or f"Twilio HTTP {code}", "code": parsed.get("code")}
        # Error 573002: try next assigned Trial From number if available
        if str(parsed.get("code") or "") == "573002" or "isn't assigned to this verified voice recipient" in msg.lower():
            continue
        break

    return last_err


async def handle_twilio_stream_ws(ws, call_id: str, voice_pipeline, llm_engine, crm_store, finalize_fn) -> None:
    """Bidirectional Twilio <Connect><Stream> handler routed into our self-hosted open-source voice stack."""
    stream_sid = ""
    audio_buffer = bytearray()
    silence_frames = 0
    SILENCE_RMS = 350
    SILENCE_FRAMES_FOR_TURN = 40  # ~800ms pause at 20ms Twilio packets

    async def speak_mulaw(text: str, language: str):
        if not stream_sid:
            return
        wav = await asyncio.to_thread(voice_pipeline.synthesize_wav, text, language)
        if not wav or len(wav) <= 44:
            return
        pcm8k = downsample_16k_to_8k_pcm16(wav[44:])
        mulaw = pcm16_to_mulaw(pcm8k)
        for i in range(0, len(mulaw), 160):
            payload = base64.b64encode(mulaw[i : i + 160]).decode("ascii")
            await ws.send_json({"event": "media", "streamSid": stream_sid, "media": {"payload": payload}})
            await asyncio.sleep(0.018)

    try:
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            ev = msg.get("event")

            if ev == "start":
                stream_sid = msg.get("streamSid") or (msg.get("start") or {}).get("streamSid") or ""
                call_doc = crm_store.get_call(call_id)
                if call_doc:
                    agent_cfg = crm_store.get_agent(call_doc.get("agent_id") or "")
                    greeting, lang = llm_engine.build_opening_greeting(call_doc, agent_cfg=agent_cfg)
                    await speak_mulaw(greeting, lang)
                continue

            if ev == "media" and (msg.get("media") or {}).get("payload"):
                mulaw_bytes = base64.b64decode(msg["media"]["payload"])
                pcm8k = mulaw_to_pcm16(mulaw_bytes)
                cnt = len(pcm8k) // 2
                if cnt > 0:
                    samples = struct.unpack(f"<{cnt}h", pcm8k[: cnt * 2])
                    rms = (sum(s * s for s in samples) / cnt) ** 0.5
                    silence_frames = silence_frames + 1 if rms < SILENCE_RMS else 0
                audio_buffer.extend(pcm8k)

                if silence_frames >= SILENCE_FRAMES_FOR_TURN and len(audio_buffer) >= 12000:
                    pcm16k = upsample_8k_to_16k_pcm16(bytes(audio_buffer))
                    audio_buffer.clear()
                    silence_frames = 0
                    stt = await asyncio.to_thread(voice_pipeline.transcribe_pcm16, pcm16k, 16000, None)
                    user_text = (stt.get("text") or "").strip()
                    if user_text:
                        curr = crm_store.get_call(call_id) or {"language": "en", "transcript": []}
                        agent_cfg = crm_store.get_agent(curr.get("agent_id") or "")
                        transcript = list(curr.get("transcript") or [])
                        transcript.append({"role": "user", "content": user_text})
                        ans = await asyncio.to_thread(llm_engine.generate_reply, user_text, transcript[:-1], curr, curr.get("language") or "en", agent_cfg)
                        transcript.append({"role": "assistant", "content": ans["reply"], "language": ans["language"]})
                        crm_store.update_call(call_id, transcript=transcript, language=ans["language"])
                        await speak_mulaw(ans["reply"], ans["language"])
                continue

            if ev == "stop":
                break
    except Exception:
        pass
    finally:
        try:
            finalize_fn(call_id)
        except Exception:
            pass
