"""Fuerte Developers Self-Hosted AI Calling Agent — FastAPI Server.

Zero 3rd-party LLM APIs (no Gemini, Groq, OpenAI, Ravan).
Provides plug-and-play CRM REST APIs, HMAC-signed post-call webhooks, Swagger docs (/docs),
an interactive 1-click CRM Demo UI (/crm-demo), RAG inspection, optional Twilio voice webhooks
(temporary approved carrier), and a Twilio-free Asterisk AudioSocket SIP bridge (TCP port 9092).
"""

import asyncio
import json
import urllib.error
import urllib.parse
import urllib.request
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

import config
from asterisk_bridge import AudioSocketServer
from crm_store import CRMStore
from llm_engine import LocalLLMEngine
from rag_engine import LocalRAGEngine
from twilio_bridge import (
    build_gather_twiml,
    build_hangup_twiml,
    build_stream_twiml,
    fetch_twilio_call_status,
    handle_twilio_stream_ws,
    is_twilio_configured,
    place_twilio_outbound_call,
)
from voice_pipeline import SelfHostedVoicePipeline
from voice_tts import prewarm_common_phrases, prewarm_phrase, stream_neural_audio, synthesize_neural_audio, tts_capabilities

STATIC_DIR = Path(__file__).resolve().parent / "static"

rag_engine = LocalRAGEngine(config.KB_PATH)
llm_engine = LocalLLMEngine(rag_engine)
voice_pipeline = SelfHostedVoicePipeline()
crm_store = CRMStore(config.DB_PATH)
audiosocket_server = AudioSocketServer(voice_pipeline, llm_engine, crm_store)

# Live webhook test receiver inbox (for instant local demos without an external CRM)
mock_crm_inbox: List[Dict] = []
# Track Twilio CallSids for Trial accounts where Twilio blocks StatusCallback webhooks
twilio_call_sids: Dict[str, str] = {}


def _sync_twilio_call_if_ended(call_doc: Optional[Dict]) -> Optional[Dict]:
    if not call_doc or call_doc.get("channel") != "twilio" or call_doc.get("status") == "completed":
        return call_doc
    sid = twilio_call_sids.get(call_doc["call_id"])
    if not sid:
        return call_doc
    info = fetch_twilio_call_status(sid)
    if info.get("ok") and info.get("status") in {"completed", "busy", "no-answer", "failed", "canceled"}:
        end_call(call_doc["call_id"], override_duration=info.get("duration") or None)
        return crm_store.get_call(call_doc["call_id"])
    return call_doc


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        await audiosocket_server.start()
    except OSError as exc:
        print(f"Note: AudioSocket port {config.AUDIOSOCKET_PORT} skipped ({exc})")
    asyncio.create_task(prewarm_common_phrases())
    yield
    await audiosocket_server.close()


app = FastAPI(
    title="Fuerte Self-Hosted Voice AI Calling Agent",
    description=(
        "Self-hosted open-source calling agent (zero Gemini/Groq/OpenAI/Ravan) "
        "with Fuerte Developers RAG + LoRA training pipeline, optional Twilio voice bridge, "
        "Twilio-free Asterisk AudioSocket SIP bridge, "
        "and universal 1-click CRM integration APIs + HMAC-signed post-call webhooks."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


def verify_crm_key(x_crm_key: Optional[str] = Header(default=None)):
    """Optional API key guard enabled automatically when CRM_API_KEY is set in .env."""
    if config.CRM_API_KEY and x_crm_key != config.CRM_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-CRM-Key header")


class LeadCreateRequest(BaseModel):
    lead_id: Optional[str] = None
    name: str = Field(..., min_length=1, max_length=120)
    phone: str = Field(..., min_length=7, max_length=25)
    company: str = ""
    interested_in: str = ""
    previous_summary: str = ""
    notes: str = ""
    language: str = "en"
    crm_source: str = "External CRM"


class CallLeadRequest(BaseModel):
    lead_id: Optional[str] = Field(default=None, description="Existing CRM lead ID (if provided, lead details & previous summary are auto-loaded).")
    name: Optional[str] = Field(default=None, description="Lead name (required if lead_id is not stored yet).")
    phone: Optional[str] = Field(default=None, description="Lead phone in E.164 format (auto-fetched from CRM lead record — no manual typing needed).")
    company: str = ""
    interested_in: str = ""
    previous_summary: str = ""
    notes: str = ""
    language: Optional[str] = None
    webhook_url: Optional[str] = Field(default=None, description="CRM webhook URL to receive automatic post-call summary, sentiment, outcome & transcript.")
    channel: str = Field(default="crm-1click-demo", description="crm-1click-demo | twilio | asterisk-sip")


class CallTurnRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1200)


class RAGQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=3, ge=1, le=8)


def dispatch_crm_webhook(call_doc: Dict) -> Dict:
    """Send HMAC-SHA256 signed post-call summary webhook back to the CRM."""
    target_url = (call_doc.get("webhook_url") or "").strip()
    if not target_url:
        return {"delivered": False, "reason": "no_webhook_url"}

    payload = {
        "event": "call.completed",
        "call_id": call_doc["call_id"],
        "lead_id": call_doc.get("lead_id", ""),
        "name": call_doc.get("name", ""),
        "phone": call_doc.get("phone", ""),
        "company": call_doc.get("company", ""),
        "status": call_doc.get("status", "completed"),
        "duration_sec": call_doc.get("duration_sec", 0),
        "language": call_doc.get("language", "en"),
        "sentiment": call_doc.get("sentiment", "neutral"),
        "outcome": call_doc.get("outcome", "FOLLOW_UP_NEEDED"),
        "conversation_summary": call_doc.get("conversation_summary", ""),
        "previous_summary": call_doc.get("previous_summary", ""),
        "transcript": call_doc.get("transcript", []),
        "recording_path": call_doc.get("recording_path", ""),
        "ended_at": call_doc.get("ended_at", ""),
    }
    raw_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    signature = crm_store.sign_payload(config.WEBHOOK_SECRET, raw_bytes.decode("utf-8"))

    # If targeting our built-in local test receiver, deliver in-process (avoids self-deadlock on single worker)
    if "/api/crm/webhook-test-receiver" in target_url:
        mock_crm_inbox.insert(0, {"received_at": datetime.now(timezone.utc).isoformat(), "signature": signature, "payload": payload})
        if len(mock_crm_inbox) > 50:
            del mock_crm_inbox[50:]
        crm_store.update_call(call_doc["call_id"], webhook_status="delivered", webhook_response_code=200)
        crm_store.log_webhook(call_doc["call_id"], call_doc.get("lead_id", ""), target_url, payload, signature, http_status=200)
        return {"delivered": True, "http_status": 200, "signature": signature}

    req = urllib.request.Request(
        target_url,
        data=raw_bytes,
        headers={
            "Content-Type": "application/json",
            "X-Fuerte-Event": "call.completed",
            "X-Fuerte-Signature": f"sha256={signature}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=config.WEBHOOK_TIMEOUT_SEC) as resp:
            code = resp.status
            crm_store.update_call(call_doc["call_id"], webhook_status="delivered", webhook_response_code=code)
            crm_store.log_webhook(call_doc["call_id"], call_doc.get("lead_id", ""), target_url, payload, signature, http_status=code)
            return {"delivered": True, "http_status": code, "signature": signature}
    except Exception as exc:
        crm_store.update_call(call_doc["call_id"], webhook_status="failed", webhook_response_code=0)
        crm_store.log_webhook(call_doc["call_id"], call_doc.get("lead_id", ""), target_url, payload, signature, http_status=0, error=str(exc))
        return {"delivered": False, "error": str(exc)}


@app.get("/", include_in_schema=False)
@app.get("/crm-demo", include_in_schema=False)
def serve_crm_demo():
    return FileResponse(STATIC_DIR / "crm-demo.html")


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "service": "Fuerte Self-Hosted Voice AI Calling Agent",
        "third_party_llm_apis": False,
        "twilio_configured": is_twilio_configured(),
        "twilio_mode": config.TWILIO_MODE,
        "rag_kb_chunks": len(rag_engine.docs),
        "local_llm": llm_engine.check_local_llm(),
        "voice_pipeline": voice_pipeline.capabilities(),
        "tts": tts_capabilities(),
        "asterisk_audiosocket_port": config.AUDIOSOCKET_PORT,
        "db_path": str(config.DB_PATH.name),
    }


def _normalize_phone(raw: str) -> str:
    p = (raw or "").strip().replace(" ", "").replace("-", "")
    if not p:
        return p
    if config.AUTO_ADD_IN_COUNTRY_CODE and len(p) == 10 and p.isdigit() and p[0] in "6789":
        return f"+91{p}"
    if config.AUTO_ADD_IN_COUNTRY_CODE and len(p) == 12 and p.startswith("91") and p.isdigit():
        return f"+{p}"
    return p


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=900)
    lang: str = Field(default="en")


@app.get("/api/tts")
async def tts_get(text: str, lang: str = "en"):
    gen, media_type, engine = await stream_neural_audio(text, lang)
    if not gen:
        raise HTTPException(status_code=503, detail="Neural TTS unavailable")
    return StreamingResponse(gen, media_type=media_type, headers={"X-TTS-Engine": engine, "Cache-Control": "public, max-age=300"})


@app.post("/api/tts")
async def tts_post(body: TTSRequest):
    audio, media_type, engine = await synthesize_neural_audio(body.text, body.lang)
    if not audio:
        raise HTTPException(status_code=503, detail="Neural TTS unavailable")
    return Response(content=audio, media_type=media_type, headers={"X-TTS-Engine": engine})


@app.post("/api/rag/query")
def rag_query(body: RAGQueryRequest):
    return {"ok": True, "query": body.query, "hits": rag_engine.retrieve(body.query, top_k=body.top_k)}


@app.get("/api/crm/leads", dependencies=[Depends(verify_crm_key)])
def list_leads():
    leads = crm_store.list_leads()
    return {"ok": True, "count": len(leads), "leads": leads}


@app.post("/api/crm/leads", dependencies=[Depends(verify_crm_key)])
def create_or_update_lead(body: LeadCreateRequest):
    data = body.model_dump()
    data["phone"] = _normalize_phone(data.get("phone", ""))
    lead = crm_store.upsert_lead(data)
    return {"ok": True, "lead": lead}


@app.post("/api/crm/call-lead", dependencies=[Depends(verify_crm_key)])
def call_lead(body: CallLeadRequest, request: Request, background_tasks: BackgroundTasks):
    """1-Click CRM Call Trigger: passes lead_id OR full lead payload + previous summary — zero manual phone typing."""
    lead_data: Dict = {}
    if body.lead_id:
        found = crm_store.get_lead(body.lead_id)
        if found:
            lead_data = dict(found)

    phone = _normalize_phone(body.phone or lead_data.get("phone") or "")
    if not phone:
        raise HTTPException(status_code=400, detail="Lead phone not found. Pass a valid lead_id or phone in payload.")

    lead_context = {
        "lead_id": body.lead_id or lead_data.get("lead_id") or "",
        "name": body.name or lead_data.get("name") or "Customer",
        "phone": phone,
        "company": body.company or lead_data.get("company") or "",
        "interested_in": body.interested_in or lead_data.get("interested_in") or "",
        "previous_summary": body.previous_summary or lead_data.get("previous_summary") or "",
        "notes": body.notes or lead_data.get("notes") or "",
        "language": body.language or lead_data.get("language") or config.DEFAULT_LANGUAGE,
    }

    # Fail fast before polluting Call History if Twilio credentials are missing
    if body.channel == "twilio" and not is_twilio_configured():
        raise HTTPException(
            status_code=400,
            detail="Twilio credentials missing. Add TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_PHONE_NUMBER and PUBLIC_BASE_URL in custom-voice-agent/.env",
        )

    greeting, start_lang = llm_engine.build_opening_greeting(lead_context)
    default_wh = str(request.base_url).rstrip("/") + "/api/crm/webhook-test-receiver"
    webhook_url = body.webhook_url if body.webhook_url is not None else default_wh

    call_doc = crm_store.create_call({
        **lead_context,
        "language": start_lang,
        "engine": "self-hosted-local",
        "channel": body.channel,
        "status": "in_progress",
        "transcript": [{"role": "assistant", "content": greeting, "language": start_lang}],
        "webhook_url": webhook_url,
    })

    # Channel routing: browser demo | Twilio (temporary approved carrier) | Asterisk SIP (future)
    twilio_info = None
    if body.channel == "twilio":
        base_url = config.PUBLIC_BASE_URL or str(request.base_url).rstrip("/")
        twiml_url = f"{base_url}/api/twilio/twiml/{call_doc['call_id']}"
        status_url = f"{base_url}/api/twilio/status/{call_doc['call_id']}"
        tw_res = place_twilio_outbound_call(phone, twiml_url, status_url)
        if not tw_res.get("ok"):
            crm_store.update_call(call_doc["call_id"], status="failed", outcome="TWILIO_CALL_FAILED")
            raise HTTPException(status_code=400, detail=tw_res.get("error") or "Twilio outbound call failed")
        twilio_info = tw_res
        twilio_call_sids[call_doc["call_id"]] = tw_res["call_sid"]
        sip_status = f"twilio_queued:{tw_res['call_sid']}"
    elif body.channel == "asterisk-sip":
        sip_status = "ready_for_asterisk_originate"
    else:
        sip_status = "browser_demo_active"
        background_tasks.add_task(prewarm_phrase, greeting, start_lang)

    return {
        "ok": True,
        "call_id": call_doc["call_id"],
        "lead_id": call_doc["lead_id"],
        "name": call_doc["name"],
        "phone": call_doc["phone"],
        "language": start_lang,
        "opening_greeting": greeting,
        "sip_dispatch": sip_status,
        "twilio": twilio_info,
        "previous_summary_loaded": bool(lead_context["previous_summary"]),
        "call": call_doc,
    }


@app.post("/api/crm/call-lead/{call_id}/turn", dependencies=[Depends(verify_crm_key)])
def call_turn(call_id: str, body: CallTurnRequest):
    """Process one caller utterance inside an active call session (RAG + self-hosted LLM + lead context)."""
    call_doc = crm_store.get_call(call_id)
    if not call_doc:
        raise HTTPException(status_code=404, detail="Call session not found")
    if call_doc["status"] == "completed":
        raise HTTPException(status_code=400, detail="Call already completed")

    transcript = list(call_doc.get("transcript") or [])
    transcript.append({"role": "user", "content": body.text})

    result = llm_engine.generate_reply(
        user_text=body.text,
        history=transcript[:-1],
        lead_context=call_doc,
        current_lang=call_doc.get("language") or "en",
    )
    transcript.append({
        "role": "assistant",
        "content": result["reply"],
        "language": result["language"],
        "backend": result["backend"],
    })

    updated = crm_store.update_call(call_id, transcript=transcript, language=result["language"])
    return {
        "ok": True,
        "call_id": call_id,
        "reply": result["reply"],
        "language": result["language"],
        "backend": result["backend"],
        "rag_sources": result["rag_sources"],
        "call": updated,
    }


@app.post("/api/crm/call-lead/{call_id}/end", dependencies=[Depends(verify_crm_key)])
def end_call(call_id: str, override_duration: Optional[int] = None):
    """End active call (idempotent), generate summary/sentiment/outcome, update CRM lead & fire HMAC-signed webhook."""
    call_doc = crm_store.get_call(call_id)
    if not call_doc:
        raise HTTPException(status_code=404, detail="Call session not found")
    if call_doc.get("status") == "completed":
        return {
            "ok": True,
            "already_completed": True,
            "call": call_doc,
            "webhook": {
                "delivered": call_doc.get("webhook_status") == "delivered",
                "reason": "already_completed",
            },
        }

    ended_dt = datetime.now(timezone.utc)
    if override_duration is not None and override_duration >= 0:
        duration_sec = int(override_duration)
    else:
        try:
            started_dt = datetime.fromisoformat(call_doc["started_at"])
            duration_sec = max(1, int((ended_dt - started_dt).total_seconds()))
        except Exception:
            duration_sec = 0

    lead_rec = crm_store.get_lead(call_doc["lead_id"]) if call_doc.get("lead_id") else None
    summary_ctx = {**call_doc, "interested_in": (lead_rec or {}).get("interested_in") or call_doc.get("interested_in") or ""}
    summary = llm_engine.summarize_call(summary_ctx, call_doc.get("transcript") or [])
    updated = crm_store.update_call(
        call_id,
        status="completed",
        duration_sec=duration_sec,
        ended_at=ended_dt.isoformat(),
        **summary,
    )

    # Update the lead's stored previous_summary only when actual conversation happened (never wipe notes on NO_RESPONSE!)
    if updated and updated.get("lead_id"):
        if summary["outcome"] != "NO_RESPONSE":
            crm_store.upsert_lead({
                "lead_id": updated["lead_id"],
                "previous_summary": summary["conversation_summary"],
                "status": "QUALIFIED" if summary["outcome"] == "DEMO_OR_CALLBACK_REQUESTED" else "CONTACTED",
            })

    wh_result = dispatch_crm_webhook(updated) if updated else {"delivered": False}
    final_call = crm_store.get_call(call_id)
    return {"ok": True, "call": final_call, "webhook": wh_result}


@app.get("/api/crm/calls", dependencies=[Depends(verify_crm_key)])
def list_calls():
    calls = [_sync_twilio_call_if_ended(c) for c in crm_store.list_calls()]
    return {"ok": True, "count": len(calls), "calls": calls}


@app.get("/api/crm/calls/{call_id}", dependencies=[Depends(verify_crm_key)])
def get_call(call_id: str):
    call_doc = _sync_twilio_call_if_ended(crm_store.get_call(call_id))
    if not call_doc:
        raise HTTPException(status_code=404, detail="Call session not found")
    return {"ok": True, "call": call_doc}


@app.get("/api/crm/webhooks", dependencies=[Depends(verify_crm_key)])
def list_webhooks():
    return {"ok": True, "webhooks": crm_store.list_webhook_logs(), "mock_crm_inbox": mock_crm_inbox}


@app.post("/api/crm/webhook-test-receiver")
async def webhook_test_receiver(request: Request):
    """Mock CRM endpoint so reviewers can verify signed post-call webhooks immediately."""
    raw = (await request.body()).decode("utf-8")
    sig = request.headers.get("X-Fuerte-Signature", "")
    expected = "sha256=" + crm_store.sign_payload(config.WEBHOOK_SECRET, raw)
    payload = json.loads(raw) if raw else {}
    mock_crm_inbox.insert(0, {
        "received_at": datetime.now(timezone.utc).isoformat(),
        "signature_valid": sig == expected,
        "payload": payload,
    })
    return JSONResponse({"ok": True, "received": True, "signature_valid": sig == expected})


@app.websocket("/ws/voice-call/{call_id}")
async def ws_voice_call(ws: WebSocket, call_id: str):
    """Live bidirectional WebSocket for browser mic/text testing (zero Twilio)."""
    await ws.accept()
    call_doc = crm_store.get_call(call_id)
    if not call_doc:
        await ws.send_json({"type": "error", "message": "Call session not found"})
        await ws.close()
        return

    try:
        while True:
            msg = await ws.receive_json()
            if msg.get("type") == "text":
                user_text = (msg.get("text") or "").strip()
                if not user_text:
                    continue
                curr = crm_store.get_call(call_id) or call_doc
                transcript = list(curr.get("transcript") or [])
                transcript.append({"role": "user", "content": user_text})
                ans = await asyncio.to_thread(
                    llm_engine.generate_reply, user_text, transcript[:-1], curr, curr.get("language") or "en"
                )
                transcript.append({"role": "assistant", "content": ans["reply"], "language": ans["language"]})
                crm_store.update_call(call_id, transcript=transcript, language=ans["language"])
                await ws.send_json({"type": "reply", **ans})
            elif msg.get("type") == "end":
                res = end_call(call_id)
                await ws.send_json({"type": "ended", **res})
                break
    except WebSocketDisconnect:
        pass


# ── Twilio Voice Webhooks (Uses ZERO Gemini/Groq/OpenAI — only local RAG + Ollama/vLLM!) ──

async def _twilio_play_url(base_url: str, text: str, lang: str) -> str:
    """Pre-warm & return our fast Aura-1/Edge-TTS URL for Twilio <Play>, or '' to gracefully fall back to <Say>."""
    if not (config.TTS_TWILIO_PLAY and base_url.startswith("https://") and text):
        return ""
    audio, _, _ = await synthesize_neural_audio(text, lang)
    if not audio:
        return ""
    qs = urllib.parse.urlencode({"lang": "hi" if lang == "hi" else "en", "text": text[:600]})
    return f"{base_url}/api/tts?{qs}"


async def _build_twilio_twiml_response(call_id: str, request: Request) -> Response:
    """Initial TwiML returned to Twilio when call connects (knows CRM lead & previous summary!)."""
    call_doc = crm_store.get_call(call_id)
    if not call_doc:
        call_doc = crm_store.create_call({
            "call_id": call_id,
            "phone": "Twilio-Inbound",
            "name": "Caller",
            "channel": "twilio",
            "engine": "self-hosted-local",
            "language": config.DEFAULT_LANGUAGE,
        })
    greeting, lang = llm_engine.build_opening_greeting(call_doc)
    base_url = config.PUBLIC_BASE_URL or str(request.base_url).rstrip("/")
    mode = (request.query_params.get("mode") or config.TWILIO_MODE or "gather").lower()

    if mode == "stream":
        wss_base = base_url.replace("https://", "wss://").replace("http://", "ws://")
        xml = build_stream_twiml(f"{wss_base}/ws/twilio-stream/{call_id}", call_id)
    else:
        action_url = f"{base_url}/api/twilio/gather/{call_id}"
        play_url = await _twilio_play_url(base_url, greeting, lang)
        xml = build_gather_twiml(greeting, action_url, language=lang, next_silence=1, play_url=play_url)
    return Response(content=xml, media_type="text/xml")


@app.get("/api/twilio/twiml/{call_id}")
async def twilio_twiml_get(call_id: str, request: Request):
    return await _build_twilio_twiml_response(call_id, request)


@app.post("/api/twilio/twiml/{call_id}")
async def twilio_twiml_post(call_id: str, request: Request):
    return await _build_twilio_twiml_response(call_id, request)


@app.post("/api/twilio/gather/{call_id}")
async def twilio_gather(call_id: str, request: Request):
    """Handle caller speech/DTMF turn on Twilio Gather using self-hosted RAG + local LLM."""
    form = await request.form()
    raw_speech = str(form.get("SpeechResult") or "").strip()
    confidence = str(form.get("Confidence") or "").strip()
    digits = str(form.get("Digits") or "").strip()
    try:
        silence = max(0, int(request.query_params.get("silence") or 0))
    except ValueError:
        silence = 0
    print(f"[TWILIO_GATHER] call={call_id} speech={raw_speech!r} conf={confidence} digits={digits!r} silence={silence}", flush=True)
    base_url = config.PUBLIC_BASE_URL or str(request.base_url).rstrip("/")
    action_url = f"{base_url}/api/twilio/gather/{call_id}"

    call_doc = crm_store.get_call(call_id)
    if not call_doc:
        return Response(content=build_hangup_twiml("Sorry, this call session could not be found."), media_type="text/xml")

    lang = call_doc.get("language") or "en"

    # DTMF shortcuts: 1=English, 2=Hindi, 0=Human Callback
    if digits and not raw_speech:
        if digits == "2":
            crm_store.update_call(call_id, language="hi")
            msg = "हिंदी भाषा चुन ली गई है। बताइए मैं क्या मदद कर सकती हूँ?"
            play_url = await _twilio_play_url(base_url, msg, "hi")
            xml = build_gather_twiml(msg, action_url, language="hi", next_silence=0, play_url=play_url)
            return Response(content=xml, media_type="text/xml")
        if digits == "1":
            crm_store.update_call(call_id, language="en")
            msg = "Switched to English. How can I assist you?"
            play_url = await _twilio_play_url(base_url, msg, "en")
            xml = build_gather_twiml(msg, action_url, language="en", next_silence=0, play_url=play_url)
            return Response(content=xml, media_type="text/xml")
        if digits == "0":
            await asyncio.to_thread(end_call, call_id)
            msg = "हमारी सीनियर टीम जल्द ही आपसे संपर्क करेगी। धन्यवाद!" if lang == "hi" else "Our senior team will call you back shortly. Thank you!"
            play_url = await _twilio_play_url(base_url, msg, lang)
            return Response(content=build_hangup_twiml(msg, language=lang, play_url=play_url), media_type="text/xml")

    # Explicit hangup phrase
    if raw_speech and raw_speech.lower().strip(".!? ") in {"bye", "goodbye", "alvida", "tata", "hang up", "disconnect", "call cut karo"}:
        await asyncio.to_thread(end_call, call_id)
        msg = "Fuerte Developers से बात करने के लिए धन्यवाद। आपका दिन शुभ हो!" if lang == "hi" else "Thank you for speaking with Fuerte Developers. Have a great day!"
        play_url = await _twilio_play_url(base_url, msg, lang)
        return Response(content=build_hangup_twiml(msg, language=lang, play_url=play_url), media_type="text/xml")

    if raw_speech:
        # Phonetic cleanup for common Indian telephony STT mishearings
        cleaned = raw_speech
        low = cleaned.lower().strip(".!? ")
        if low in {"hu r u", "hu ru", "who r u"}:
            cleaned = "who are you"
        cleaned = (
            cleaned.replace("fuerta", "fuerte")
            .replace("fuerza", "fuerte")
            .replace("foundation", "founder and founded")
            .replace("Foundation", "founder and founded")
            .replace("servicing", "services")
            .replace("Servicing", "services")
            .replace("billing is fear", "billing sphere")
            .replace("board lens", "botlens")
            .replace("bot lens", "botlens")
            .replace("apka care", "aapka care")
            .replace("apka parking", "aapka parking")
            .replace("fide pro", "faidepro")
        )
        turn_res = await asyncio.to_thread(call_turn, call_id, CallTurnRequest(text=cleaned))
        print(f"[TWILIO_REPLY] call={call_id} lang={turn_res['language']} kb={turn_res['rag_sources']} reply={turn_res['reply'][:100]!r}", flush=True)
        play_url = await _twilio_play_url(base_url, turn_res["reply"], turn_res["language"])
        xml = build_gather_twiml(turn_res["reply"], action_url, language=turn_res["language"], next_silence=0, play_url=play_url)
        return Response(content=xml, media_type="text/xml")

    # Silence handling
    if silence >= 3:
        await asyncio.to_thread(end_call, call_id)
        msg = "लगता है आप व्यस्त हैं। हम बाद में कॉल करेंगे, धन्यवाद!" if lang == "hi" else "It seems you may be busy right now. We will follow up later. Thank you!"
        play_url = await _twilio_play_url(base_url, msg, lang)
        return Response(content=build_hangup_twiml(msg, language=lang, play_url=play_url), media_type="text/xml")

    prompt = "जी, मैं सुन रही हूँ, बताइए?" if lang == "hi" else "Yes, I'm listening. Please go ahead."
    play_url = await _twilio_play_url(base_url, prompt, lang)
    return Response(content=build_gather_twiml(prompt, action_url, language=lang, next_silence=silence + 1, play_url=play_url), media_type="text/xml")


@app.post("/api/twilio/status/{call_id}")
async def twilio_status(call_id: str, request: Request):
    """Twilio StatusCallback: finalizes call summary & fires HMAC-signed CRM webhook."""
    form = await request.form()
    status = str(form.get("CallStatus") or "").lower()
    if status in {"completed", "busy", "no-answer", "failed", "canceled"}:
        call_doc = crm_store.get_call(call_id)
        if call_doc and call_doc.get("status") != "completed":
            end_call(call_id)
    return Response(status_code=204)


@app.websocket("/ws/twilio-stream/{call_id}")
async def ws_twilio_stream(ws: WebSocket, call_id: str):
    """Paid Twilio <Connect><Stream> WebSocket routed to our self-hosted Faster-Whisper + Qwen + Piper stack."""
    await ws.accept()
    await handle_twilio_stream_ws(ws, call_id, voice_pipeline, llm_engine, crm_store, end_call)
