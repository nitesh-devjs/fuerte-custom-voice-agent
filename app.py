"""Fuerte Developers Self-Hosted AI Calling Agent — FastAPI Server.

Zero 3rd-party LLM APIs (no Gemini, Groq, OpenAI, Ravan).
Implements full Ravan.ai (Agni)-class voice calling capabilities tailored for Fuerte Developers:
- Strict KB-grounded conversational AI (zero Wikipedia / off-topic drift like "Forecasting typically...")
- Multi-agent persona builder + prompt_dynamic_variables
- Dynamic Knowledge Base (text + SSRF-safe live URL indexing)
- Outbound Campaigns with IST calling window, concurrency, retry, and DND opt-out compliance
- Live Twilio `<Dial>` human transfer, optional call recording callback, multi-From Trial pool fallback
- Built-in live tools (appointment booking, callback logging, DND marking, custom webhook tools)
- Universal 1-click CRM APIs (`/api/crm/*` AND Ravan-compatible `/api/v1/*`) + HMAC-signed webhooks + retry
- Twilio-free Asterisk AudioSocket SIP bridge (TCP port 9092)
"""

import asyncio
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

import config
from asterisk_bridge import AudioSocketServer
from crm_store import CRMStore
from llm_engine import ACK_RE, GOODBYE_TURN_RE, GREETING_RE, HANGUP_RE, LocalLLMEngine, normalize_telephony_stt
from rag_engine import LocalRAGEngine, fetch_url_text, is_safe_public_url
from twilio_bridge import (
    build_gather_twiml,
    build_hangup_twiml,
    build_redirect_twiml,
    build_stream_twiml,
    build_transfer_twiml,
    fetch_twilio_call_status,
    handle_twilio_stream_ws,
    is_twilio_configured,
    place_twilio_outbound_call,
)
from voice_pipeline import SelfHostedVoicePipeline
from voice_tts import (
    FILLER_PHRASES,
    get_audio_token,
    get_cached_audio_token,
    prewarm_common_phrases,
    prewarm_phrase,
    store_audio_token,
    stream_neural_audio,
    synthesize_neural_audio,
    tts_capabilities,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

crm_store = CRMStore(config.DB_PATH)
rag_engine = LocalRAGEngine(config.KB_PATH)
rag_engine.sync_extra_docs(crm_store.list_kb_docs())
llm_engine = LocalLLMEngine(rag_engine)
voice_pipeline = SelfHostedVoicePipeline()
audiosocket_server = AudioSocketServer(voice_pipeline, llm_engine, crm_store)

mock_crm_inbox: List[Dict] = []
twilio_call_sids: Dict[str, str] = {}
twilio_debug_events: List[Dict] = []
_TURN_JOBS: Dict[str, Dict[str, Any]] = {}
TWILIO_DIRECT_WAIT_SEC = 4.6
TWILIO_POLL_WAIT_SEC = 4.6
TWILIO_MAX_POLL_RETRIES = 2


def _prune_turn_jobs() -> None:
    now = time.monotonic()
    stale = [jid for jid, info in _TURN_JOBS.items() if now - info.get("created_at", now) > 120.0]
    for jid in stale:
        _TURN_JOBS.pop(jid, None)


def _record_twilio_event(ev: Dict) -> None:
    twilio_debug_events.insert(0, {"ts": datetime.now(timezone.utc).isoformat(), **ev})
    if len(twilio_debug_events) > 40:
        del twilio_debug_events[40:]


def _ist_hour_now() -> int:
    return (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).hour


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
    rag_engine.sync_extra_docs(crm_store.list_kb_docs())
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
        "Ravan.ai (Agni)-class self-hosted voice AI calling platform (zero Gemini/Groq/OpenAI/Ravan) "
        "with strict Fuerte Developers KB grounding, dynamic agent personas, live KB URL indexing, "
        "outbound campaigns + DND compliance, live Twilio `<Dial>` human transfer, AI call analytics, "
        "Asterisk AudioSocket SIP bridge, and CRM APIs (`/api/crm/*` + `/api/v1/*`)."
    ),
    version="2.0.0",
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


def verify_crm_key(x_crm_key: Optional[str] = Header(default=None), x_api_key: Optional[str] = Header(default=None)):
    """Optional API key guard enabled automatically when CRM_API_KEY is set in .env (accepts X-CRM-Key or X-Api-Key)."""
    provided = x_crm_key or x_api_key
    if config.CRM_API_KEY and provided != config.CRM_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-CRM-Key / X-Api-Key header")


# ── Pydantic Models ──────────────────────────────────────────────────────────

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
    custom_vars: Dict[str, Any] = Field(default_factory=dict)


class BulkLeadsImportRequest(BaseModel):
    leads: List[LeadCreateRequest]


class CallLeadRequest(BaseModel):
    lead_id: Optional[str] = Field(default=None, description="Existing CRM lead ID (auto-loads lead details & previous summary).")
    agent_id: Optional[str] = Field(default=None, description="Configured agent ID (defaults to default Riya agent).")
    name: Optional[str] = Field(default=None)
    phone: Optional[str] = Field(default=None)
    company: str = ""
    interested_in: str = ""
    previous_summary: str = ""
    notes: str = ""
    language: Optional[str] = None
    dynamic_variables: Dict[str, Any] = Field(default_factory=dict)
    webhook_url: Optional[str] = None
    channel: str = Field(default="crm-1click-demo", description="crm-1click-demo | twilio | asterisk-sip")
    from_phone: str = ""
    campaign_id: str = ""


class V1CreateCallRequest(BaseModel):
    type: str = "outbound_call"
    agent_id: Optional[str] = None
    from_phone_number: str = ""
    to_phone_number: Optional[str] = None
    lead_id: Optional[str] = None
    name: Optional[str] = None
    company: str = ""
    interested_in: str = ""
    previous_summary: str = ""
    notes: str = ""
    language: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    prompt_dynamic_variables: Dict[str, Any] = Field(default_factory=dict)
    webhook_url: Optional[str] = None
    channel: str = "crm-1click-demo"


class CallTurnRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1200)


class RAGQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=3, ge=1, le=8)


class AgentUpsertRequest(BaseModel):
    agent_id: Optional[str] = None
    name: str = Field(..., min_length=1, max_length=120)
    assistant_name: str = "Riya"
    company_name: str = "Fuerte Developers Pvt. Ltd."
    language: str = "en"
    greeting_en: str = ""
    greeting_hi: str = ""
    persona_prompt: str = ""
    voice_en: str = "en-IN-NeerjaExpressiveNeural"
    voice_hi: str = "hi-IN-SwaraNeural"
    transfer_phone: str = ""
    strict_grounding: bool = True
    record_calls: bool = False
    max_duration_sec: int = 600
    webhook_url: str = ""
    custom_tools: List[Dict[str, Any]] = Field(default_factory=list)
    is_default: bool = False


class KBDocRequest(BaseModel):
    doc_id: Optional[str] = None
    title: str = Field(..., min_length=1, max_length=180)
    category: str = "custom"
    keywords: Any = Field(default_factory=list)
    content_en: str = Field(..., min_length=5, max_length=4000)
    content_hi: str = ""
    source_url: str = ""


class KBIndexUrlRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=500)
    title: str = ""
    category: str = "website"
    keywords: Any = Field(default_factory=list)


class CampaignCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    agent_id: str = "riya_fuerte"
    channel: str = "crm-1click-demo"
    lead_ids: List[str] = Field(default_factory=list)
    window_start_hour: int = Field(default=9, ge=0, le=23)
    window_end_hour: int = Field(default=21, ge=1, le=24)
    max_retries: int = Field(default=2, ge=0, le=5)
    concurrency: int = Field(default=1, ge=1, le=10)


class CampaignLaunchRequest(BaseModel):
    ignore_window: bool = False


class AppointmentRequest(BaseModel):
    call_id: str = ""
    lead_id: str = ""
    name: str = Field(..., min_length=1, max_length=120)
    phone: str = ""
    company: str = ""
    requested_slot: str = "Next available slot"
    topic: str = "Fuerte Developers Demo"
    notes: str = ""


class DNDRequest(BaseModel):
    phone: str = Field(..., min_length=7, max_length=25)
    reason: str = "manual_dnd"


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=900)
    lang: str = Field(default="en")


# ── Helpers ──────────────────────────────────────────────────────────────────

def _normalize_phone(raw: str) -> str:
    p = (raw or "").strip().replace(" ", "").replace("-", "")
    if not p:
        return p
    if config.AUTO_ADD_IN_COUNTRY_CODE and len(p) == 10 and p.isdigit() and p[0] in "6789":
        return f"+91{p}"
    if config.AUTO_ADD_IN_COUNTRY_CODE and len(p) == 12 and p.startswith("91") and p.isdigit():
        return f"+{p}"
    return p


def _deliver_webhook_payload(call_id: str, lead_id: str, target_url: str, payload: Dict) -> Dict:
    raw_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    signature = crm_store.sign_payload(config.WEBHOOK_SECRET, raw_bytes.decode("utf-8"))

    if "/api/crm/webhook-test-receiver" in target_url:
        mock_crm_inbox.insert(0, {
            "received_at": datetime.now(timezone.utc).isoformat(),
            "signature": signature,
            "signature_valid": True,
            "payload": payload,
        })
        if len(mock_crm_inbox) > 50:
            del mock_crm_inbox[50:]
        crm_store.update_call(call_id, webhook_status="delivered", webhook_response_code=200)
        crm_store.log_webhook(call_id, lead_id, target_url, payload, signature, http_status=200)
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
            crm_store.update_call(call_id, webhook_status="delivered", webhook_response_code=code)
            crm_store.log_webhook(call_id, lead_id, target_url, payload, signature, http_status=code)
            return {"delivered": True, "http_status": code, "signature": signature}
    except Exception as exc:
        crm_store.update_call(call_id, webhook_status="failed", webhook_response_code=0)
        crm_store.log_webhook(call_id, lead_id, target_url, payload, signature, http_status=0, error=str(exc))
        return {"delivered": False, "error": str(exc)}


def dispatch_crm_webhook(call_doc: Dict) -> Dict:
    target_url = (call_doc.get("webhook_url") or "").strip()
    if not target_url:
        return {"delivered": False, "reason": "no_webhook_url"}

    payload = {
        "event": "call.completed",
        "call_id": call_doc["call_id"],
        "agent_id": call_doc.get("agent_id", "riya_fuerte"),
        "lead_id": call_doc.get("lead_id", ""),
        "name": call_doc.get("name", ""),
        "phone": call_doc.get("phone", ""),
        "company": call_doc.get("company", ""),
        "status": call_doc.get("status", "completed"),
        "duration_sec": call_doc.get("duration_sec", 0),
        "language": call_doc.get("language", "en"),
        "sentiment": call_doc.get("sentiment", "neutral"),
        "outcome": call_doc.get("outcome", "FOLLOW_UP_NEEDED"),
        "disposition": call_doc.get("disposition", ""),
        "lead_score": call_doc.get("lead_score", 0),
        "action_items": call_doc.get("action_items", []),
        "extracted_fields": call_doc.get("extracted_fields", {}),
        "conversation_summary": call_doc.get("conversation_summary", ""),
        "previous_summary": call_doc.get("previous_summary", ""),
        "transcript": call_doc.get("transcript", []),
        "recording_url": call_doc.get("recording_url", ""),
        "recording_path": call_doc.get("recording_path", ""),
        "ended_at": call_doc.get("ended_at", ""),
    }
    return _deliver_webhook_payload(call_doc["call_id"], call_doc.get("lead_id", ""), target_url, payload)


def _fire_custom_tools(agent_cfg: Dict, call_doc: Dict, tool_action: Optional[Dict]) -> None:
    if not tool_action:
        return
    tools = agent_cfg.get("custom_tools") or []
    for t in tools:
        url = str(t.get("url") or "").strip()
        if not url or not is_safe_public_url(url):
            continue
        if t.get("event") and t.get("event") != tool_action.get("name"):
            continue
        try:
            body = json.dumps({"event": tool_action.get("name"), "call_id": call_doc.get("call_id"), "lead_id": call_doc.get("lead_id"), "phone": call_doc.get("phone"), "data": tool_action}).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
            urllib.request.urlopen(req, timeout=3)
        except Exception:
            pass


def _execute_tool_action(call_doc: Dict, agent_cfg: Dict, tool_action: Optional[Dict]) -> None:
    if not tool_action:
        return
    name = tool_action.get("name")
    if name == "mark_dnd" and call_doc.get("phone"):
        crm_store.add_dnd(call_doc["phone"], reason="caller_opt_out", source_call_id=call_doc["call_id"])
    elif name == "book_appointment":
        crm_store.create_appointment({
            "call_id": call_doc["call_id"],
            "lead_id": call_doc.get("lead_id", ""),
            "name": call_doc.get("name", "Caller"),
            "phone": call_doc.get("phone", ""),
            "company": call_doc.get("company", ""),
            "requested_slot": tool_action.get("requested_slot") or "Next available slot",
            "topic": call_doc.get("interested_in") or "Fuerte Developers Demo",
            "notes": tool_action.get("notes", ""),
        })
    _fire_custom_tools(agent_cfg, call_doc, tool_action)


def _create_call_internal(body: CallLeadRequest, request: Request, background_tasks: Optional[BackgroundTasks] = None) -> Dict:
    lead_data: Dict = {}
    if body.lead_id:
        found = crm_store.get_lead(body.lead_id)
        if found:
            lead_data = dict(found)

    phone = _normalize_phone(body.phone or lead_data.get("phone") or "")
    if not phone:
        raise HTTPException(status_code=400, detail="Lead phone not found. Pass a valid lead_id or phone in payload.")

    if crm_store.is_dnd(phone):
        raise HTTPException(status_code=400, detail=f"Number {phone} is on the DND (Do-Not-Call) list.")

    agent_cfg = crm_store.get_agent(body.agent_id or "")
    dyn_vars = {**(lead_data.get("custom_vars") or {}), **(body.dynamic_variables or {})}

    lead_context = {
        "lead_id": body.lead_id or lead_data.get("lead_id") or "",
        "name": body.name or lead_data.get("name") or "Customer",
        "phone": phone,
        "company": body.company or lead_data.get("company") or "",
        "interested_in": body.interested_in or lead_data.get("interested_in") or "",
        "previous_summary": body.previous_summary or lead_data.get("previous_summary") or "",
        "notes": body.notes or lead_data.get("notes") or "",
        "language": body.language or lead_data.get("language") or agent_cfg.get("language") or config.DEFAULT_LANGUAGE,
        "dynamic_variables": dyn_vars,
    }

    if body.channel == "twilio" and not is_twilio_configured():
        raise HTTPException(
            status_code=400,
            detail="Twilio credentials missing. Add TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_PHONE_NUMBER and PUBLIC_BASE_URL in env.",
        )

    greeting, start_lang = llm_engine.build_opening_greeting(lead_context, agent_cfg=agent_cfg)
    default_wh = agent_cfg.get("webhook_url") or (str(request.base_url).rstrip("/") + "/api/crm/webhook-test-receiver")
    webhook_url = body.webhook_url if body.webhook_url is not None else default_wh

    call_doc = crm_store.create_call({
        **lead_context,
        "agent_id": agent_cfg.get("agent_id", "riya_fuerte"),
        "campaign_id": body.campaign_id,
        "language": start_lang,
        "engine": "self-hosted-local",
        "channel": body.channel,
        "status": "in_progress",
        "transcript": [{"role": "assistant", "content": greeting, "language": start_lang}],
        "webhook_url": webhook_url,
    })

    twilio_info = None
    if body.channel == "twilio":
        base_url = config.PUBLIC_BASE_URL or str(request.base_url).rstrip("/")
        twiml_url = f"{base_url}/api/twilio/twiml/{call_doc['call_id']}"
        status_url = f"{base_url}/api/twilio/status/{call_doc['call_id']}"
        rec_url = f"{base_url}/api/twilio/recording/{call_doc['call_id']}"
        do_record = bool(agent_cfg.get("record_calls") or config.RECORD_CALLS)
        tw_res = place_twilio_outbound_call(
            phone,
            twiml_url,
            status_url,
            from_phone=body.from_phone,
            record=do_record,
            recording_callback_url=rec_url if do_record else "",
        )
        if not tw_res.get("ok"):
            crm_store.update_call(call_doc["call_id"], status="failed", outcome="TWILIO_CALL_FAILED", disposition="failed")
            raise HTTPException(status_code=400, detail=tw_res.get("error") or "Twilio outbound call failed")
        twilio_info = tw_res
        twilio_call_sids[call_doc["call_id"]] = tw_res["call_sid"]
        sip_status = f"twilio_queued:{tw_res['call_sid']}"
        if background_tasks is not None:
            background_tasks.add_task(prewarm_phrase, greeting, start_lang)
    elif body.channel == "asterisk-sip":
        sip_status = "ready_for_asterisk_originate"
    else:
        sip_status = "browser_demo_active"
        if background_tasks is not None:
            background_tasks.add_task(prewarm_phrase, greeting, start_lang)

    return {
        "ok": True,
        "call_id": call_doc["call_id"],
        "agent_id": agent_cfg.get("agent_id", "riya_fuerte"),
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


# ── UI & Health Routes ───────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
@app.get("/crm-demo", include_in_schema=False)
def serve_crm_demo():
    return FileResponse(STATIC_DIR / "crm-demo.html")


@app.get("/api/ping", include_in_schema=False)
def ping():
    """Ultra-lightweight keep-alive ping (<2ms) for uptime monitors on Render Free Tier."""
    return {"ok": True}


@app.get("/api/health")
def health():
    from_cnt = len([p for p in (config.TWILIO_PHONE_NUMBER or "").split(",") if p.strip()])
    return {
        "ok": True,
        "version": "2.0.0",
        "service": "Fuerte Self-Hosted Voice AI Calling Agent",
        "third_party_llm_apis": False,
        "strict_kb_grounding": config.STRICT_KB_GROUNDING,
        "twilio_configured": is_twilio_configured(),
        "twilio_mode": config.TWILIO_MODE,
        "twilio_from_candidates": from_cnt,
        "transfer_configured": bool(config.TRANSFER_PHONE_NUMBER),
        "rag_kb_chunks": len(rag_engine.docs),
        "agents_count": len(crm_store.list_agents()),
        "dnd_count": len(crm_store.list_dnd()),
        "local_llm": llm_engine.check_local_llm(),
        "voice_pipeline": voice_pipeline.capabilities(),
        "tts": tts_capabilities(),
        "asterisk_audiosocket_port": config.AUDIOSOCKET_PORT,
        "db_path": str(config.DB_PATH.name),
    }


@app.get("/api/debug/twilio-events")
def get_twilio_debug_events():
    return {"ok": True, "count": len(twilio_debug_events), "events": twilio_debug_events}


@app.get("/api/tts-cache/{token}.mp3")
@app.head("/api/tts-cache/{token}.mp3", include_in_schema=False)
async def tts_cached_mp3(token: str, request: Request):
    """Serve pre-synthesized MP3 with GET/HEAD + 206 Range + fixed Content-Length for rock-solid Twilio <Play>."""
    item = get_audio_token(token)
    if not item:
        _record_twilio_event({"event": "tts_cache_miss", "token": token, "method": request.method})
        raise HTTPException(status_code=404, detail="Audio clip expired or not found")
    audio, media_type = item
    total = len(audio)
    base_headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "public, max-age=3600",
        "X-TTS-Engine": "edge_tts_token_cached",
    }
    if request.method == "HEAD":
        return Response(content=b"", media_type=media_type, headers={**base_headers, "Content-Length": str(total)})

    rng = request.headers.get("range") or request.headers.get("Range") or ""
    if rng.startswith("bytes="):
        try:
            spec = rng.replace("bytes=", "").split(",")[0].strip()
            s_str, e_str = spec.split("-", 1)
            start = int(s_str) if s_str else 0
            end = int(e_str) if e_str else total - 1
            start = max(0, min(start, total - 1))
            end = max(start, min(end, total - 1))
            chunk = audio[start : end + 1]
            return Response(
                content=chunk,
                status_code=206,
                media_type=media_type,
                headers={
                    **base_headers,
                    "Content-Range": f"bytes {start}-{end}/{total}",
                    "Content-Length": str(len(chunk)),
                },
            )
        except Exception:
            pass

    return Response(content=audio, media_type=media_type, headers={**base_headers, "Content-Length": str(total)})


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
    normalized = normalize_telephony_stt(body.query)
    return {"ok": True, "query": body.query, "normalized_query": normalized, "hits": rag_engine.retrieve(normalized, top_k=body.top_k)}


# ── Analytics, Agents, KB, Campaigns, Appointments, DND ──────────────────────

@app.get("/api/crm/analytics", dependencies=[Depends(verify_crm_key)])
def get_analytics():
    return {"ok": True, "metrics": crm_store.dashboard_metrics(rag_kb_count=len(rag_engine.docs))}


@app.get("/api/v1/agents", dependencies=[Depends(verify_crm_key)])
@app.get("/api/crm/agents", dependencies=[Depends(verify_crm_key)])
def list_agents():
    return {"ok": True, "agents": crm_store.list_agents()}


@app.post("/api/v1/agents", dependencies=[Depends(verify_crm_key)])
@app.post("/api/crm/agents", dependencies=[Depends(verify_crm_key)])
def upsert_agent(body: AgentUpsertRequest):
    data = body.model_dump()
    if data.get("transfer_phone"):
        data["transfer_phone"] = _normalize_phone(data["transfer_phone"])
    agent = crm_store.upsert_agent(data)
    return {"ok": True, "agent": agent}


@app.delete("/api/v1/agents/{agent_id}", dependencies=[Depends(verify_crm_key)])
@app.delete("/api/crm/agents/{agent_id}", dependencies=[Depends(verify_crm_key)])
def delete_agent(agent_id: str):
    if not crm_store.delete_agent(agent_id):
        raise HTTPException(status_code=400, detail="Cannot delete default agent or agent not found.")
    return {"ok": True}


@app.get("/api/crm/kb", dependencies=[Depends(verify_crm_key)])
def list_kb():
    return {
        "ok": True,
        "total_chunks": len(rag_engine.docs),
        "base_count": len(rag_engine.base_docs),
        "custom_docs": crm_store.list_kb_docs(),
        "base_docs": [{"id": d.get("id"), "category": d.get("category"), "title": d.get("title"), "content_en": d.get("content_en")} for d in rag_engine.base_docs],
    }


@app.post("/api/crm/kb", dependencies=[Depends(verify_crm_key)])
def add_kb_doc(body: KBDocRequest):
    doc = crm_store.upsert_kb_doc(body.model_dump())
    rag_engine.sync_extra_docs(crm_store.list_kb_docs())
    return {"ok": True, "doc": doc, "total_chunks": len(rag_engine.docs)}


@app.post("/api/crm/kb/index-url", dependencies=[Depends(verify_crm_key)])
def index_kb_url(body: KBIndexUrlRequest):
    res = fetch_url_text(body.url)
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("error") or "Failed to index URL")
    kws = body.keywords if body.keywords else [w for w in (body.title or res["title"]).lower().split() if len(w) > 3][:8]
    doc = crm_store.upsert_kb_doc({
        "title": body.title or res["title"],
        "category": body.category,
        "keywords": kws,
        "content_en": res["content"],
        "content_hi": res["content"],
        "source_url": res["url"],
    })
    rag_engine.sync_extra_docs(crm_store.list_kb_docs())
    return {"ok": True, "doc": doc, "total_chunks": len(rag_engine.docs)}


@app.delete("/api/crm/kb/{doc_id}", dependencies=[Depends(verify_crm_key)])
def delete_kb_doc(doc_id: str):
    if not crm_store.delete_kb_doc(doc_id):
        raise HTTPException(status_code=404, detail="Custom KB doc not found")
    rag_engine.sync_extra_docs(crm_store.list_kb_docs())
    return {"ok": True, "total_chunks": len(rag_engine.docs)}


@app.get("/api/crm/campaigns", dependencies=[Depends(verify_crm_key)])
def list_campaigns():
    return {"ok": True, "campaigns": crm_store.list_campaigns()}


@app.post("/api/crm/campaigns", dependencies=[Depends(verify_crm_key)])
def create_campaign(body: CampaignCreateRequest):
    camp = crm_store.create_campaign(body.model_dump())
    return {"ok": True, "campaign": camp}


@app.post("/api/crm/campaigns/{campaign_id}/launch", dependencies=[Depends(verify_crm_key)])
def launch_campaign(campaign_id: str, request: Request, body: CampaignLaunchRequest = CampaignLaunchRequest()):
    camp = crm_store.get_campaign(campaign_id)
    if not camp:
        raise HTTPException(status_code=404, detail="Campaign not found")
    hr = _ist_hour_now()
    if not body.ignore_window and not (camp["window_start_hour"] <= hr < camp["window_end_hour"]):
        raise HTTPException(
            status_code=400,
            detail=f"Outside IST calling window ({camp['window_start_hour']}:00-{camp['window_end_hour']}:00 IST; current {hr}:00 IST).",
        )
    results = []
    for lid in camp.get("lead_ids") or []:
        ld = crm_store.get_lead(lid)
        if not ld:
            results.append({"lead_id": lid, "status": "skipped_missing"})
            continue
        if crm_store.is_dnd(ld["phone"]):
            results.append({"lead_id": lid, "phone": ld["phone"], "status": "skipped_dnd"})
            continue
        try:
            call_res = _create_call_internal(
                CallLeadRequest(lead_id=lid, agent_id=camp["agent_id"], channel=camp["channel"], campaign_id=campaign_id),
                request,
            )
            results.append({"lead_id": lid, "phone": ld["phone"], "call_id": call_res["call_id"], "status": "initiated"})
        except HTTPException as exc:
            results.append({"lead_id": lid, "phone": ld["phone"], "status": "failed", "error": exc.detail})
    updated = crm_store.update_campaign(campaign_id, status="running" if results else "empty", results=results)
    return {"ok": True, "campaign": updated, "results": results}


@app.post("/api/crm/campaigns/{campaign_id}/pause", dependencies=[Depends(verify_crm_key)])
def pause_campaign(campaign_id: str):
    if not crm_store.get_campaign(campaign_id):
        raise HTTPException(status_code=404, detail="Campaign not found")
    return {"ok": True, "campaign": crm_store.update_campaign(campaign_id, status="paused")}


@app.get("/api/crm/appointments", dependencies=[Depends(verify_crm_key)])
def list_appointments():
    return {"ok": True, "appointments": crm_store.list_appointments()}


@app.post("/api/crm/appointments", dependencies=[Depends(verify_crm_key)])
def create_appointment(body: AppointmentRequest):
    data = body.model_dump()
    if data.get("phone"):
        data["phone"] = _normalize_phone(data["phone"])
    return {"ok": True, "appointment": crm_store.create_appointment(data)}


@app.get("/api/crm/dnd", dependencies=[Depends(verify_crm_key)])
def list_dnd():
    return {"ok": True, "dnd": crm_store.list_dnd()}


@app.post("/api/crm/dnd", dependencies=[Depends(verify_crm_key)])
def add_dnd(body: DNDRequest):
    return {"ok": True, "entry": crm_store.add_dnd(_normalize_phone(body.phone), reason=body.reason)}


@app.delete("/api/crm/dnd/{phone}", dependencies=[Depends(verify_crm_key)])
def remove_dnd(phone: str):
    crm_store.remove_dnd(_normalize_phone(phone))
    return {"ok": True}


# ── CRM Leads & Call Lifecycle (plus Ravan.ai /api/v1/calling aliases) ───────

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


@app.post("/api/crm/leads/import", dependencies=[Depends(verify_crm_key)])
def import_leads(body: BulkLeadsImportRequest):
    imported = []
    for item in body.leads[:200]:
        d = item.model_dump()
        d["phone"] = _normalize_phone(d.get("phone", ""))
        imported.append(crm_store.upsert_lead(d))
    return {"ok": True, "imported_count": len(imported), "leads": imported}


@app.post("/api/crm/call-lead", dependencies=[Depends(verify_crm_key)])
def call_lead(body: CallLeadRequest, request: Request, background_tasks: BackgroundTasks):
    """1-Click CRM Call Trigger: passes lead_id OR full lead payload + previous summary + dynamic_variables."""
    return _create_call_internal(body, request, background_tasks)


@app.post("/api/v1/calling/create-call", dependencies=[Depends(verify_crm_key)])
def v1_create_call(body: V1CreateCallRequest, request: Request, background_tasks: BackgroundTasks):
    """Ravan.ai-compatible Calling API endpoint."""
    lead_id = body.lead_id or (body.metadata.get("crm_lead_id") if isinstance(body.metadata, dict) else None)
    adapted = CallLeadRequest(
        lead_id=lead_id,
        agent_id=body.agent_id,
        name=body.name,
        phone=body.to_phone_number,
        company=body.company,
        interested_in=body.interested_in,
        previous_summary=body.previous_summary,
        notes=body.notes,
        language=body.language,
        dynamic_variables=body.prompt_dynamic_variables,
        webhook_url=body.webhook_url,
        channel=body.channel,
        from_phone=body.from_phone_number,
    )
    return _create_call_internal(adapted, request, background_tasks)


@app.get("/api/v1/calling/call-sessions/{call_id}", dependencies=[Depends(verify_crm_key)])
def v1_get_call_session(call_id: str):
    call_doc = _sync_twilio_call_if_ended(crm_store.get_call(call_id))
    if not call_doc:
        raise HTTPException(status_code=404, detail="Call session not found")
    return {"ok": True, "call": call_doc}


@app.post("/api/crm/call-lead/{call_id}/turn", dependencies=[Depends(verify_crm_key)])
def call_turn(call_id: str, body: CallTurnRequest):
    call_doc = crm_store.get_call(call_id)
    if not call_doc:
        raise HTTPException(status_code=404, detail="Call session not found")
    if call_doc["status"] == "completed":
        raise HTTPException(status_code=400, detail="Call already completed")

    agent_cfg = crm_store.get_agent(call_doc.get("agent_id") or "")
    transcript = list(call_doc.get("transcript") or [])
    transcript.append({"role": "user", "content": body.text})

    result = llm_engine.generate_reply(
        user_text=body.text,
        history=transcript[:-1],
        lead_context=call_doc,
        current_lang=call_doc.get("language") or "en",
        agent_cfg=agent_cfg,
    )
    _execute_tool_action(call_doc, agent_cfg, result.get("tool_action"))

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
        "tool_action": result.get("tool_action"),
        "call": updated,
    }


@app.post("/api/crm/call-lead/{call_id}/end", dependencies=[Depends(verify_crm_key)])
def end_call(call_id: str, override_duration: Optional[int] = None):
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

    if updated and updated.get("lead_id") and summary["outcome"] != "NO_RESPONSE":
        crm_store.upsert_lead({
            "lead_id": updated["lead_id"],
            "previous_summary": summary["conversation_summary"],
            "status": "DND" if summary["outcome"] == "DND_REQUESTED" else ("QUALIFIED" if summary["outcome"] == "DEMO_OR_CALLBACK_REQUESTED" else "CONTACTED"),
            "last_call_outcome": summary["outcome"],
            "last_lead_score": summary["lead_score"],
            "dnd": summary["outcome"] == "DND_REQUESTED",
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


@app.post("/api/crm/webhooks/{webhook_id}/retry", dependencies=[Depends(verify_crm_key)])
def retry_webhook(webhook_id: str):
    entry = crm_store.get_webhook_log(webhook_id)
    if not entry:
        raise HTTPException(status_code=404, detail="Webhook log not found")
    res = _deliver_webhook_payload(entry["call_id"], entry.get("lead_id", ""), entry["target_url"], entry["payload"])
    return {"ok": True, "webhook": res}


@app.post("/api/crm/webhook-test-receiver")
async def webhook_test_receiver(request: Request):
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
                agent_cfg = crm_store.get_agent(curr.get("agent_id") or "")
                transcript = list(curr.get("transcript") or [])
                transcript.append({"role": "user", "content": user_text})
                ans = await asyncio.to_thread(
                    llm_engine.generate_reply, user_text, transcript[:-1], curr, curr.get("language") or "en", agent_cfg
                )
                _execute_tool_action(curr, agent_cfg, ans.get("tool_action"))
                transcript.append({"role": "assistant", "content": ans["reply"], "language": ans["language"]})
                crm_store.update_call(call_id, transcript=transcript, language=ans["language"])
                await ws.send_json({"type": "reply", **ans})
            elif msg.get("type") == "end":
                res = end_call(call_id)
                await ws.send_json({"type": "ended", **res})
                break
    except WebSocketDisconnect:
        pass


# ── Twilio Voice Webhooks ────────────────────────────────────────────────────

async def _twilio_play_meta(base_url: str, text: str, lang: str, call_id: str = "", timeout_sec: float = 9.0) -> tuple[str, int]:
    """Pre-warm & return (short `/api/tts-cache/{token}.mp3` URL, tts_ms) for Twilio <Play>."""
    if not (config.TTS_TWILIO_PLAY and base_url.startswith("https://") and text):
        return "", 0
    clean_text = text[:600]
    t0 = asyncio.get_running_loop().time()
    try:
        audio, media_type, eng = await asyncio.wait_for(synthesize_neural_audio(clean_text, lang), timeout=timeout_sec)
    except (asyncio.TimeoutError, Exception) as exc:
        tts_ms = int((asyncio.get_running_loop().time() - t0) * 1000)
        _record_twilio_event({
            "event": "tts_fallback_say",
            "call_id": call_id,
            "lang": lang,
            "tts_ms": tts_ms,
            "text_len": len(clean_text),
            "err": repr(exc)[:180],
        })
        print(f"[TWILIO_TTS_FALLBACK] call={call_id} tts_ms={tts_ms} len={len(clean_text)} err={exc!r}", flush=True)
        return "", tts_ms
    tts_ms = int((asyncio.get_running_loop().time() - t0) * 1000)
    if not audio:
        return "", tts_ms
    token = store_audio_token(clean_text, lang, audio, media_type or "audio/mpeg")
    return f"{base_url}/api/tts-cache/{token}.mp3", tts_ms


async def _twilio_play_url(base_url: str, text: str, lang: str, call_id: str = "", timeout_sec: float = 4.2) -> str:
    url, _ = await _twilio_play_meta(base_url, text, lang, call_id=call_id, timeout_sec=timeout_sec)
    return url


def _cached_filler_response(base_url: str, job_id: str, lang: str, attempt: int) -> Response:
    """Instant (<10ms) same-voice Riya filler + <Redirect> poll — keeps every Twilio webhook <5s!"""
    norm_lang = "hi" if lang == "hi" else "en"
    pair = FILLER_PHRASES[norm_lang]
    phrase = pair[0] if attempt <= 0 else pair[1]
    token = get_cached_audio_token(phrase, norm_lang)
    play_url = f"{base_url}/api/tts-cache/{token}.mp3" if token and base_url.startswith("https://") else ""
    redirect_url = f"{base_url}/api/twilio/poll/{job_id}?attempt={attempt + 1}"
    return Response(content=build_redirect_twiml(redirect_url, play_url=play_url, pause_sec=1), media_type="text/xml")


async def _run_greeting_job(call_id: str, base_url: str, action_url: str, greeting: str, lang: str) -> Dict[str, Any]:
    play_url, tts_ms = await _twilio_play_meta(base_url, greeting, lang, call_id=call_id, timeout_sec=11.0)
    xml = build_gather_twiml(greeting, action_url, language=lang, next_silence=1, play_url=play_url)
    return {"xml": xml, "end_call": False, "tts_ms": tts_ms, "used_play": bool(play_url), "lang": lang}


async def _run_gather_turn_job(call_id: str, cleaned: str, raw_speech: str, conf_str: str, base_url: str, action_url: str) -> Dict[str, Any]:
    t0 = time.monotonic()
    turn_res = await asyncio.to_thread(call_turn, call_id, CallTurnRequest(text=cleaned))
    print(f"[TWILIO_REPLY] call={call_id} lang={turn_res['language']} backend={turn_res['backend']} kb={turn_res['rag_sources']} reply={turn_res['reply'][:100]!r}", flush=True)
    action = turn_res.get("tool_action") or {}
    play_url, tts_ms = await _twilio_play_meta(base_url, turn_res["reply"], turn_res["language"], call_id=call_id, timeout_sec=11.0)
    total_ms = int((time.monotonic() - t0) * 1000)
    _record_twilio_event({
        "event": "gather_turn",
        "call_id": call_id,
        "speech": raw_speech[:100],
        "conf": conf_str,
        "backend": turn_res["backend"],
        "lang": turn_res["language"],
        "total_ms": total_ms,
        "tts_ms": tts_ms,
        "text_len": len(turn_res["reply"]),
        "used_play": bool(play_url),
        "play_url": play_url,
    })
    should_end = False
    if action.get("name") == "mark_dnd":
        should_end = True
        xml = build_hangup_twiml(turn_res["reply"], language=turn_res["language"], play_url=play_url)
    elif action.get("name") == "transfer_call" and action.get("transfer_phone"):
        should_end = True
        xml = build_transfer_twiml(turn_res["reply"], action["transfer_phone"], language=turn_res["language"], play_url=play_url)
    else:
        xml = build_gather_twiml(turn_res["reply"], action_url, language=turn_res["language"], next_silence=0, play_url=play_url)
    return {"xml": xml, "end_call": should_end, "tts_ms": tts_ms, "used_play": bool(play_url), "lang": turn_res["language"]}


def _start_turn_job(coro_fn, call_id: str, lang: str, action_url: str) -> tuple[str, Dict[str, Any]]:
    """Run turn/greeting coroutine in a loop-independent daemon thread so poll works across any event loop."""
    _prune_turn_jobs()
    job_id = uuid.uuid4().hex[:12]
    done_ev = threading.Event()
    info: Dict[str, Any] = {
        "done_ev": done_ev,
        "result": None,
        "error": None,
        "call_id": call_id,
        "lang": lang,
        "action_url": action_url,
        "created_at": time.monotonic(),
    }
    _TURN_JOBS[job_id] = info

    def _worker() -> None:
        try:
            info["result"] = asyncio.run(coro_fn())
        except Exception as exc:
            info["error"] = exc
        finally:
            done_ev.set()

    threading.Thread(target=_worker, daemon=True).start()
    return job_id, info


async def _await_job_or_filler(
    job_id: str,
    info: Dict[str, Any],
    call_id: str,
    base_url: str,
    action_url: str,
    lang: str,
    background_tasks: BackgroundTasks,
    wait_sec: float = TWILIO_DIRECT_WAIT_SEC,
    attempt: int = 0,
) -> Response:
    finished = await asyncio.to_thread(info["done_ev"].wait, wait_sec)
    if finished:
        _TURN_JOBS.pop(job_id, None)
        if info.get("error") is not None:
            raise info["error"]
        res = info["result"]
        if res.get("end_call"):
            background_tasks.add_task(end_call, call_id)
        return Response(content=res["xml"], media_type="text/xml")
    _record_twilio_event({"event": "poll_redirect", "call_id": call_id, "job_id": job_id, "attempt": attempt, "lang": lang})
    return _cached_filler_response(base_url, job_id, lang, attempt=attempt)


async def _build_twilio_twiml_response(call_id: str, request: Request, background_tasks: BackgroundTasks) -> Response:
    base_url = config.PUBLIC_BASE_URL or str(request.base_url).rstrip("/")
    try:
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
        agent_cfg = crm_store.get_agent(call_doc.get("agent_id") or "")
        greeting, lang = llm_engine.build_opening_greeting(call_doc, agent_cfg=agent_cfg)
        mode = (request.query_params.get("mode") or config.TWILIO_MODE or "gather").lower()

        if mode == "stream":
            wss_base = base_url.replace("https://", "wss://").replace("http://", "ws://")
            xml = build_stream_twiml(f"{wss_base}/ws/twilio-stream/{call_id}", call_id)
            return Response(content=xml, media_type="text/xml")

        action_url = f"{base_url}/api/twilio/gather/{call_id}"
        job_id, info = _start_turn_job(
            lambda: _run_greeting_job(call_id, base_url, action_url, greeting, lang),
            call_id,
            lang,
            action_url,
        )
        return await _await_job_or_filler(job_id, info, call_id, base_url, action_url, lang, background_tasks, wait_sec=TWILIO_DIRECT_WAIT_SEC, attempt=0)
    except Exception as exc:
        print(f"[TWILIO_TWIML_ERR] call={call_id} err={exc!r}", flush=True)
        action_url = f"{base_url}/api/twilio/gather/{call_id}"
        return Response(
            content=build_gather_twiml("Hello, this is Riya from Fuerte Developers. How can I help you today?", action_url, language="en", next_silence=1),
            media_type="text/xml",
        )


@app.post("/api/twilio/twiml/{call_id}")
@app.get("/api/twilio/twiml/{call_id}", include_in_schema=False)
@app.head("/api/twilio/twiml/{call_id}", include_in_schema=False)
async def twilio_twiml(call_id: str, request: Request, background_tasks: BackgroundTasks):
    if request.method == "HEAD":
        return Response(content=b"", media_type="text/xml")
    return await _build_twilio_twiml_response(call_id, request, background_tasks)


@app.post("/api/twilio/poll/{job_id}")
@app.get("/api/twilio/poll/{job_id}", include_in_schema=False)
async def twilio_poll(job_id: str, request: Request, background_tasks: BackgroundTasks):
    """Continue a slow turn (>4.6s) without ever hitting Twilio's 15s HTTP webhook timeout or changing voice."""
    base_url = config.PUBLIC_BASE_URL or str(request.base_url).rstrip("/")
    try:
        attempt = max(1, int(request.query_params.get("attempt") or 1))
    except ValueError:
        attempt = 1
    info = _TURN_JOBS.get(job_id)
    if not info:
        fallback_action = f"{base_url}/api/twilio/gather/recovered_{uuid.uuid4().hex[:8]}"
        return Response(content=build_gather_twiml("Sorry, I missed that. Could you please repeat your question?", fallback_action, language="en", next_silence=0), media_type="text/xml")

    call_id = info["call_id"]
    lang = info.get("lang") or "en"
    action_url = info["action_url"]
    try:
        finished = await asyncio.to_thread(info["done_ev"].wait, TWILIO_POLL_WAIT_SEC)
        if finished:
            _TURN_JOBS.pop(job_id, None)
            if info.get("error") is not None:
                raise info["error"]
            res = info["result"]
            if res.get("end_call"):
                background_tasks.add_task(end_call, call_id)
            return Response(content=res["xml"], media_type="text/xml")
        if attempt < TWILIO_MAX_POLL_RETRIES:
            return _cached_filler_response(base_url, job_id, lang, attempt=attempt)
        _TURN_JOBS.pop(job_id, None)
        msg = "माफ़ कीजिए, जवाब में थोड़ा समय लग गया। कृपया अपना सवाल एक बार फिर दोहराइए।" if lang == "hi" else "Sorry, that took a little too long. Could you please ask your question again?"
        return Response(content=build_gather_twiml(msg, action_url, language=lang, next_silence=0), media_type="text/xml")
    except Exception as exc:
        _TURN_JOBS.pop(job_id, None)
        _record_twilio_event({"event": "poll_exception", "call_id": call_id, "job_id": job_id, "err": repr(exc)[:220]})
        msg = "माफ़ कीजिए, कुछ तकनीकी दिक्कत आई। कृपया अपना सवाल दोहराइए।" if lang == "hi" else "Sorry, there was a brief glitch. Could you please repeat your question?"
        return Response(content=build_gather_twiml(msg, action_url, language=lang, next_silence=0), media_type="text/xml")


@app.post("/api/twilio/gather/{call_id}")
async def twilio_gather(call_id: str, request: Request, background_tasks: BackgroundTasks):
    """Handle caller speech/DTMF turn on Twilio Gather (<5s guaranteed response, non-blocking end_call)."""
    base_url = config.PUBLIC_BASE_URL or str(request.base_url).rstrip("/")
    action_url = f"{base_url}/api/twilio/gather/{call_id}"
    lang = "en"
    try:
        form = await request.form()
        raw_speech = str(form.get("SpeechResult") or "").strip()
        conf_str = str(form.get("Confidence") or "").strip()
        digits = str(form.get("Digits") or "").strip()
        try:
            silence = max(0, int(request.query_params.get("silence") or 0))
        except ValueError:
            silence = 0
        print(f"[TWILIO_GATHER] call={call_id} speech={raw_speech!r} conf={conf_str} digits={digits!r} silence={silence}", flush=True)

        call_doc = crm_store.get_call(call_id)
        if not call_doc:
            # Recover seamlessly if Render Free Tier recycled mid-call (NEVER hang up on caller!)
            call_doc = crm_store.create_call({
                "call_id": call_id,
                "phone": "Twilio-Recovered",
                "name": "Caller",
                "channel": "twilio",
                "engine": "self-hosted-local",
                "language": config.DEFAULT_LANGUAGE,
            })

        agent_cfg = crm_store.get_agent(call_doc.get("agent_id") or "")
        lang = call_doc.get("language") or "en"

        if digits and not raw_speech:
            if digits == "2":
                crm_store.update_call(call_id, language="hi")
                msg = "हिंदी भाषा चुन ली गई है। बताइए मैं क्या मदद कर सकती हूँ?"
                play_url = await _twilio_play_url(base_url, msg, "hi", call_id=call_id, timeout_sec=4.0)
                return Response(content=build_gather_twiml(msg, action_url, language="hi", next_silence=0, play_url=play_url), media_type="text/xml")
            if digits == "1":
                crm_store.update_call(call_id, language="en")
                msg = "Switched to English. How can I assist you?"
                play_url = await _twilio_play_url(base_url, msg, "en", call_id=call_id, timeout_sec=4.0)
                return Response(content=build_gather_twiml(msg, action_url, language="en", next_silence=0, play_url=play_url), media_type="text/xml")
            if digits == "0":
                xfer = (agent_cfg.get("transfer_phone") or config.TRANSFER_PHONE_NUMBER or "").strip()
                background_tasks.add_task(end_call, call_id)
                if xfer:
                    msg = "हमारी सीनियर टीम से अभी कनेक्ट कर रही हूँ।" if lang == "hi" else "Connecting you to our senior team right now."
                    play_url = await _twilio_play_url(base_url, msg, lang, call_id=call_id, timeout_sec=3.8)
                    return Response(content=build_transfer_twiml(msg, xfer, language=lang, play_url=play_url), media_type="text/xml")
                msg = "हमारी सीनियर टीम जल्द ही आपसे संपर्क करेगी। धन्यवाद!" if lang == "hi" else "Our senior team will call you back shortly. Thank you!"
                play_url = await _twilio_play_url(base_url, msg, lang, call_id=call_id, timeout_sec=3.8)
                return Response(content=build_hangup_twiml(msg, language=lang, play_url=play_url), media_type="text/xml")

        if raw_speech and HANGUP_RE.search(raw_speech):
            background_tasks.add_task(end_call, call_id)
            msg = "Fuerte Developers से बात करने के लिए धन्यवाद। आपका दिन शुभ हो!" if lang == "hi" else "Thank you for speaking with Fuerte Developers. Have a great day!"
            play_url = await _twilio_play_url(base_url, msg, lang, call_id=call_id, timeout_sec=3.8)
            return Response(content=build_hangup_twiml(msg, language=lang, play_url=play_url), media_type="text/xml")

        if raw_speech:
            cleaned = normalize_telephony_stt(raw_speech)

            if conf_str:
                try:
                    conf = float(conf_str)
                except ValueError:
                    conf = 1.0
                if conf < config.MIN_STT_CONFIDENCE and not rag_engine.retrieve(cleaned, top_k=1) and not (GREETING_RE.search(cleaned) or ACK_RE.search(cleaned) or GOODBYE_TURN_RE.search(cleaned)):
                    prompt = "माफ़ कीजिए, आपकी आवाज़ साफ़ नहीं आई। कृपया अपना सवाल एक बार फिर दोहराइए।" if lang == "hi" else "Sorry, your voice wasn't clear. Could you please repeat your question?"
                    play_url = await _twilio_play_url(base_url, prompt, lang, call_id=call_id, timeout_sec=3.8)
                    return Response(content=build_gather_twiml(prompt, action_url, language=lang, next_silence=silence + 1, play_url=play_url), media_type="text/xml")

            job_id, info = _start_turn_job(
                lambda: _run_gather_turn_job(call_id, cleaned, raw_speech, conf_str, base_url, action_url),
                call_id,
                lang,
                action_url,
            )
            return await _await_job_or_filler(job_id, info, call_id, base_url, action_url, lang, background_tasks, wait_sec=TWILIO_DIRECT_WAIT_SEC, attempt=0)

        if silence >= 3:
            background_tasks.add_task(end_call, call_id)
            msg = "लगता है आप व्यस्त हैं। हम बाद में कॉल करेंगे, धन्यवाद!" if lang == "hi" else "It seems you may be busy right now. We will follow up later. Thank you!"
            play_url = await _twilio_play_url(base_url, msg, lang, call_id=call_id, timeout_sec=3.8)
            return Response(content=build_hangup_twiml(msg, language=lang, play_url=play_url), media_type="text/xml")

        prompt = "जी, मैं सुन रही हूँ, बताइए?" if lang == "hi" else "Yes, I'm listening. Please go ahead."
        play_url = await _twilio_play_url(base_url, prompt, lang, call_id=call_id, timeout_sec=3.8)
        return Response(content=build_gather_twiml(prompt, action_url, language=lang, next_silence=silence + 1, play_url=play_url), media_type="text/xml")
    except Exception as exc:
        _record_twilio_event({"event": "gather_exception", "call_id": call_id, "err": repr(exc)[:220]})
        print(f"[TWILIO_GATHER_ERR] call={call_id} err={exc!r}", flush=True)
        fallback = "माफ़ कीजिए, कुछ तकनीकी दिक्कत आई। कृपया अपना सवाल एक बार फिर दोहराइए।" if lang == "hi" else "Sorry, there was a brief glitch. Could you please repeat your question?"
        return Response(content=build_gather_twiml(fallback, action_url, language=lang, next_silence=0), media_type="text/xml")


@app.post("/api/twilio/status/{call_id}")
async def twilio_status(call_id: str, request: Request):
    form = await request.form()
    status = str(form.get("CallStatus") or "").lower()
    if status in {"completed", "busy", "no-answer", "failed", "canceled"}:
        call_doc = crm_store.get_call(call_id)
        if call_doc and call_doc.get("status") != "completed":
            end_call(call_id)
    return Response(status_code=204)


@app.post("/api/twilio/recording/{call_id}")
async def twilio_recording(call_id: str, request: Request):
    form = await request.form()
    rec_url = str(form.get("RecordingUrl") or "").strip()
    if rec_url:
        crm_store.update_call(call_id, recording_url=f"{rec_url}.mp3" if not rec_url.endswith(".mp3") else rec_url)
    return Response(status_code=204)


@app.websocket("/ws/twilio-stream/{call_id}")
async def ws_twilio_stream(ws: WebSocket, call_id: str):
    await ws.accept()
    await handle_twilio_stream_ws(ws, call_id, voice_pipeline, llm_engine, crm_store, end_call)
