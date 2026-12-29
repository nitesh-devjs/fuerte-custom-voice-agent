"""SQLite persistent store for Ravan.ai-grade CRM Voice Agent Console.

Stores Leads, Agents, Dynamic Knowledge Base Docs, Campaigns, Appointments,
DND/Opt-out List, Call Sessions (with dispositions/lead_score/action_items/recording_url),
and HMAC-SHA256 Signed Webhook Logs. Safely migrates existing SQLite DBs in place.
"""

import hashlib
import hmac
import json
import sqlite3
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


DEFAULT_AGENT = {
    "agent_id": "riya_fuerte",
    "name": "Riya — Fuerte Sales & Support",
    "assistant_name": "Riya",
    "company_name": "Fuerte Developers Pvt. Ltd.",
    "language": "en",
    "greeting_en": "",
    "greeting_hi": "",
    "persona_prompt": (
        "You handle inbound and outbound CRM calls for Fuerte Developers (fuertedevelopers.in & fuertedevelopers.com). "
        "Qualify lead interest across Marketing/SEO/Ads, Web/App/ERP Development, Branding & Packaging, "
        "Business Tax/GST/Trademark Legal, and SaaS products (Billing Sphere, FD CRM, BOTLens, Aapka Care, Aapka Parking, FAIDEPRO). "
        "Offer a free consultation or demo booking naturally."
    ),
    "voice_en": "en-IN-NeerjaExpressiveNeural",
    "voice_hi": "hi-IN-SwaraNeural",
    "transfer_phone": "",
    "strict_grounding": 0,
    "record_calls": 0,
    "max_duration_sec": 600,
    "webhook_url": "",
    "custom_tools": [],
    "is_default": 1,
}

DEFAULT_LEADS = [
    {
        "lead_id": "FD-1001",
        "name": "Rahul Sharma",
        "phone": "+919825011223",
        "company": "Apex Retail Mart",
        "interested_in": "Billing Sphere POS",
        "previous_summary": "Requested a cloud POS billing demo for 3 retail stores in Rajkot; asked about GST tax invoices and Excel export.",
        "notes": "Preferred language: English. Best time: afternoon.",
        "language": "en",
        "crm_source": "FD CRM",
        "status": "NEW",
    },
    {
        "lead_id": "FD-1002",
        "name": "Priya Patel",
        "phone": "+919898044556",
        "company": "CarePlus Clinic",
        "interested_in": "Aapka Care",
        "previous_summary": "Clinic manager exploring digital prescriptions, lab report uploads, and receptionist/doctor role logins.",
        "notes": "Asked if Hindi onboarding is available.",
        "language": "hi",
        "crm_source": "FD CRM",
        "status": "FOLLOW_UP",
    },
    {
        "lead_id": "FD-1003",
        "name": "Vikram Mehta",
        "phone": "+919712099887",
        "company": "BuildWell Infra",
        "interested_in": "FD CRM + BOTLens",
        "previous_summary": "Needs 360-degree face attendance kiosk synced with HRMS payroll and WhatsApp Business Cloud lead campaigns.",
        "notes": "Decision maker. Interested in a free consultation next week.",
        "language": "en",
        "crm_source": "Zoho CRM",
        "status": "QUALIFIED",
    },
]


class CRMStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._seed_defaults()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _ensure_column(self, conn: sqlite3.Connection, table: str, col: str, ddl: str) -> None:
        cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if col not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS leads (
                    lead_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    phone TEXT NOT NULL,
                    company TEXT DEFAULT '',
                    interested_in TEXT DEFAULT '',
                    previous_summary TEXT DEFAULT '',
                    notes TEXT DEFAULT '',
                    language TEXT DEFAULT 'en',
                    crm_source TEXT DEFAULT 'Custom CRM',
                    status TEXT DEFAULT 'NEW',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS calls (
                    call_id TEXT PRIMARY KEY,
                    lead_id TEXT DEFAULT '',
                    name TEXT DEFAULT '',
                    phone TEXT NOT NULL,
                    company TEXT DEFAULT '',
                    previous_summary TEXT DEFAULT '',
                    notes TEXT DEFAULT '',
                    language TEXT DEFAULT 'en',
                    engine TEXT DEFAULT 'self-hosted-local',
                    channel TEXT DEFAULT 'crm-api',
                    status TEXT DEFAULT 'in_progress',
                    outcome TEXT DEFAULT '',
                    sentiment TEXT DEFAULT 'neutral',
                    conversation_summary TEXT DEFAULT '',
                    transcript_json TEXT DEFAULT '[]',
                    duration_sec INTEGER DEFAULT 0,
                    recording_path TEXT DEFAULT '',
                    webhook_url TEXT DEFAULT '',
                    webhook_status TEXT DEFAULT 'none',
                    webhook_response_code INTEGER DEFAULT 0,
                    started_at TEXT NOT NULL,
                    ended_at TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS webhook_logs (
                    id TEXT PRIMARY KEY,
                    call_id TEXT NOT NULL,
                    lead_id TEXT DEFAULT '',
                    target_url TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    signature TEXT NOT NULL,
                    http_status INTEGER DEFAULT 0,
                    error TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agents (
                    agent_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    assistant_name TEXT DEFAULT 'Riya',
                    company_name TEXT DEFAULT 'Fuerte Developers Pvt. Ltd.',
                    language TEXT DEFAULT 'en',
                    greeting_en TEXT DEFAULT '',
                    greeting_hi TEXT DEFAULT '',
                    persona_prompt TEXT DEFAULT '',
                    voice_en TEXT DEFAULT 'en-IN-NeerjaExpressiveNeural',
                    voice_hi TEXT DEFAULT 'hi-IN-SwaraNeural',
                    transfer_phone TEXT DEFAULT '',
                    strict_grounding INTEGER DEFAULT 1,
                    record_calls INTEGER DEFAULT 0,
                    max_duration_sec INTEGER DEFAULT 600,
                    webhook_url TEXT DEFAULT '',
                    custom_tools_json TEXT DEFAULT '[]',
                    is_default INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS kb_documents (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    category TEXT DEFAULT 'custom',
                    keywords_json TEXT DEFAULT '[]',
                    content_en TEXT NOT NULL,
                    content_hi TEXT DEFAULT '',
                    source_url TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS campaigns (
                    campaign_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    agent_id TEXT DEFAULT 'riya_fuerte',
                    channel TEXT DEFAULT 'crm-1click-demo',
                    status TEXT DEFAULT 'draft',
                    lead_ids_json TEXT DEFAULT '[]',
                    window_start_hour INTEGER DEFAULT 9,
                    window_end_hour INTEGER DEFAULT 21,
                    max_retries INTEGER DEFAULT 2,
                    concurrency INTEGER DEFAULT 1,
                    results_json TEXT DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS appointments (
                    appointment_id TEXT PRIMARY KEY,
                    call_id TEXT DEFAULT '',
                    lead_id TEXT DEFAULT '',
                    name TEXT DEFAULT '',
                    phone TEXT DEFAULT '',
                    company TEXT DEFAULT '',
                    requested_slot TEXT DEFAULT '',
                    topic TEXT DEFAULT '',
                    notes TEXT DEFAULT '',
                    status TEXT DEFAULT 'pending',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS dnd_list (
                    phone TEXT PRIMARY KEY,
                    reason TEXT DEFAULT '',
                    source_call_id TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );
                """
            )
            # Non-destructive migrations for existing SQLite databases
            self._ensure_column(conn, "leads", "dnd", "INTEGER DEFAULT 0")
            self._ensure_column(conn, "leads", "custom_vars_json", "TEXT DEFAULT '{}'")
            self._ensure_column(conn, "leads", "last_call_outcome", "TEXT DEFAULT ''")
            self._ensure_column(conn, "leads", "last_lead_score", "INTEGER DEFAULT 0")

            self._ensure_column(conn, "calls", "agent_id", "TEXT DEFAULT 'riya_fuerte'")
            self._ensure_column(conn, "calls", "campaign_id", "TEXT DEFAULT ''")
            self._ensure_column(conn, "calls", "disposition", "TEXT DEFAULT ''")
            self._ensure_column(conn, "calls", "lead_score", "INTEGER DEFAULT 0")
            self._ensure_column(conn, "calls", "action_items_json", "TEXT DEFAULT '[]'")
            self._ensure_column(conn, "calls", "extracted_json", "TEXT DEFAULT '{}'")
            self._ensure_column(conn, "calls", "dynamic_vars_json", "TEXT DEFAULT '{}'")
            self._ensure_column(conn, "calls", "recording_url", "TEXT DEFAULT ''")

    def _seed_defaults(self) -> None:
        with self._conn() as conn:
            if conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0] == 0:
                now = utc_now_iso()
                conn.execute(
                    """
                    INSERT INTO agents (
                        agent_id, name, assistant_name, company_name, language,
                        greeting_en, greeting_hi, persona_prompt, voice_en, voice_hi,
                        transfer_phone, strict_grounding, record_calls, max_duration_sec,
                        webhook_url, custom_tools_json, is_default, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        DEFAULT_AGENT["agent_id"], DEFAULT_AGENT["name"], DEFAULT_AGENT["assistant_name"],
                        DEFAULT_AGENT["company_name"], DEFAULT_AGENT["language"], DEFAULT_AGENT["greeting_en"],
                        DEFAULT_AGENT["greeting_hi"], DEFAULT_AGENT["persona_prompt"], DEFAULT_AGENT["voice_en"],
                        DEFAULT_AGENT["voice_hi"], DEFAULT_AGENT["transfer_phone"], DEFAULT_AGENT["strict_grounding"],
                        DEFAULT_AGENT["record_calls"], DEFAULT_AGENT["max_duration_sec"], DEFAULT_AGENT["webhook_url"],
                        json.dumps(DEFAULT_AGENT["custom_tools"]), DEFAULT_AGENT["is_default"], now, now,
                    ),
                )
            if conn.execute("SELECT COUNT(*) FROM leads").fetchone()[0] == 0:
                now = utc_now_iso()
                for ld in DEFAULT_LEADS:
                    conn.execute(
                        """
                        INSERT INTO leads (
                            lead_id, name, phone, company, interested_in,
                            previous_summary, notes, language, crm_source, status,
                            created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            ld["lead_id"], ld["name"], ld["phone"], ld["company"],
                            ld["interested_in"], ld["previous_summary"], ld["notes"],
                            ld["language"], ld["crm_source"], ld["status"], now, now,
                        ),
                    )

    # ── Helpers ──────────────────────────────────────────────────────────────
    def _hydrate_lead(self, row: sqlite3.Row) -> Dict:
        d = dict(row)
        try:
            d["custom_vars"] = json.loads(d.pop("custom_vars_json", "{}") or "{}")
        except Exception:
            d["custom_vars"] = {}
            d.pop("custom_vars_json", None)
        d["dnd"] = bool(d.get("dnd"))
        return d

    def _hydrate_call(self, row: sqlite3.Row) -> Dict:
        doc = dict(row)
        for src, dst, default in [
            ("transcript_json", "transcript", []),
            ("action_items_json", "action_items", []),
            ("extracted_json", "extracted_fields", {}),
            ("dynamic_vars_json", "dynamic_variables", {}),
        ]:
            try:
                doc[dst] = json.loads(doc.pop(src, None) or json.dumps(default))
            except Exception:
                doc[dst] = default
                doc.pop(src, None)
        return doc

    def _hydrate_agent(self, row: sqlite3.Row) -> Dict:
        d = dict(row)
        try:
            d["custom_tools"] = json.loads(d.pop("custom_tools_json", "[]") or "[]")
        except Exception:
            d["custom_tools"] = []
            d.pop("custom_tools_json", None)
        d["strict_grounding"] = bool(d.get("strict_grounding", 1))
        d["record_calls"] = bool(d.get("record_calls", 0))
        d["is_default"] = bool(d.get("is_default", 0))
        return d

    # ── Leads ────────────────────────────────────────────────────────────────
    def list_leads(self) -> List[Dict]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM leads ORDER BY updated_at DESC").fetchall()
            return [self._hydrate_lead(r) for r in rows]

    def get_lead(self, lead_id: str) -> Optional[Dict]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM leads WHERE lead_id = ?", (lead_id,)).fetchone()
            return self._hydrate_lead(row) if row else None

    def upsert_lead(self, data: Dict) -> Dict:
        now = utc_now_iso()
        lead_id = data.get("lead_id") or f"LD-{uuid.uuid4().hex[:8].upper()}"
        existing = self.get_lead(lead_id)
        phone = (data.get("phone") or (existing or {}).get("phone") or "").strip()
        is_dnd = 1 if (data.get("dnd") or self.is_dnd(phone)) else 0
        custom_vars = data.get("custom_vars") if data.get("custom_vars") is not None else (existing or {}).get("custom_vars") or {}
        doc = {
            "lead_id": lead_id,
            "name": (data.get("name") or (existing or {}).get("name") or "CRM Lead").strip(),
            "phone": phone,
            "company": (data.get("company") or (existing or {}).get("company") or "").strip(),
            "interested_in": (data.get("interested_in") or (existing or {}).get("interested_in") or "").strip(),
            "previous_summary": (data.get("previous_summary") or (existing or {}).get("previous_summary") or "").strip(),
            "notes": (data.get("notes") or (existing or {}).get("notes") or "").strip(),
            "language": (data.get("language") or (existing or {}).get("language") or "en").strip(),
            "crm_source": (data.get("crm_source") or (existing or {}).get("crm_source") or "External CRM").strip(),
            "status": (data.get("status") or (existing or {}).get("status") or "NEW").strip(),
            "dnd": is_dnd,
            "custom_vars_json": json.dumps(custom_vars, ensure_ascii=False),
            "last_call_outcome": (data.get("last_call_outcome") or (existing or {}).get("last_call_outcome") or "").strip(),
            "last_lead_score": int(data.get("last_lead_score") if data.get("last_lead_score") is not None else (existing or {}).get("last_lead_score") or 0),
            "created_at": (existing or {}).get("created_at") or now,
            "updated_at": now,
        }
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO leads (
                    lead_id, name, phone, company, interested_in,
                    previous_summary, notes, language, crm_source, status,
                    dnd, custom_vars_json, last_call_outcome, last_lead_score,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(lead_id) DO UPDATE SET
                    name=excluded.name,
                    phone=excluded.phone,
                    company=excluded.company,
                    interested_in=excluded.interested_in,
                    previous_summary=excluded.previous_summary,
                    notes=excluded.notes,
                    language=excluded.language,
                    crm_source=excluded.crm_source,
                    status=excluded.status,
                    dnd=excluded.dnd,
                    custom_vars_json=excluded.custom_vars_json,
                    last_call_outcome=excluded.last_call_outcome,
                    last_lead_score=excluded.last_lead_score,
                    updated_at=excluded.updated_at
                """,
                tuple(doc.values()),
            )
        return self.get_lead(lead_id)  # type: ignore[return-value]

    # ── Agents ───────────────────────────────────────────────────────────────
    def list_agents(self) -> List[Dict]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM agents ORDER BY is_default DESC, updated_at DESC").fetchall()
            return [self._hydrate_agent(r) for r in rows]

    def get_agent(self, agent_id: str = "") -> Dict:
        with self._conn() as conn:
            row = None
            if agent_id:
                row = conn.execute("SELECT * FROM agents WHERE agent_id = ?", (agent_id,)).fetchone()
            if not row:
                row = conn.execute("SELECT * FROM agents WHERE is_default = 1 LIMIT 1").fetchone()
            if not row:
                row = conn.execute("SELECT * FROM agents LIMIT 1").fetchone()
            return self._hydrate_agent(row) if row else dict(DEFAULT_AGENT)

    def upsert_agent(self, data: Dict) -> Dict:
        now = utc_now_iso()
        agent_id = (data.get("agent_id") or f"ag_{uuid.uuid4().hex[:8]}").strip()
        existing = None
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM agents WHERE agent_id = ?", (agent_id,)).fetchone()
            existing = self._hydrate_agent(row) if row else None
            is_default = 1 if data.get("is_default") else (1 if (existing or {}).get("is_default") else 0)
            if is_default:
                conn.execute("UPDATE agents SET is_default = 0 WHERE agent_id != ?", (agent_id,))
            conn.execute(
                """
                INSERT INTO agents (
                    agent_id, name, assistant_name, company_name, language,
                    greeting_en, greeting_hi, persona_prompt, voice_en, voice_hi,
                    transfer_phone, strict_grounding, record_calls, max_duration_sec,
                    webhook_url, custom_tools_json, is_default, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(agent_id) DO UPDATE SET
                    name=excluded.name,
                    assistant_name=excluded.assistant_name,
                    company_name=excluded.company_name,
                    language=excluded.language,
                    greeting_en=excluded.greeting_en,
                    greeting_hi=excluded.greeting_hi,
                    persona_prompt=excluded.persona_prompt,
                    voice_en=excluded.voice_en,
                    voice_hi=excluded.voice_hi,
                    transfer_phone=excluded.transfer_phone,
                    strict_grounding=excluded.strict_grounding,
                    record_calls=excluded.record_calls,
                    max_duration_sec=excluded.max_duration_sec,
                    webhook_url=excluded.webhook_url,
                    custom_tools_json=excluded.custom_tools_json,
                    is_default=excluded.is_default,
                    updated_at=excluded.updated_at
                """,
                (
                    agent_id,
                    (data.get("name") or (existing or {}).get("name") or "AI Voice Agent").strip(),
                    (data.get("assistant_name") or (existing or {}).get("assistant_name") or "Riya").strip(),
                    (data.get("company_name") or (existing or {}).get("company_name") or "Fuerte Developers Pvt. Ltd.").strip(),
                    (data.get("language") or (existing or {}).get("language") or "en").strip(),
                    (data.get("greeting_en") if data.get("greeting_en") is not None else (existing or {}).get("greeting_en") or "").strip(),
                    (data.get("greeting_hi") if data.get("greeting_hi") is not None else (existing or {}).get("greeting_hi") or "").strip(),
                    (data.get("persona_prompt") if data.get("persona_prompt") is not None else (existing or {}).get("persona_prompt") or "").strip(),
                    (data.get("voice_en") or (existing or {}).get("voice_en") or "en-IN-NeerjaExpressiveNeural").strip(),
                    (data.get("voice_hi") or (existing or {}).get("voice_hi") or "hi-IN-SwaraNeural").strip(),
                    (data.get("transfer_phone") if data.get("transfer_phone") is not None else (existing or {}).get("transfer_phone") or "").strip(),
                    1 if (data.get("strict_grounding") if data.get("strict_grounding") is not None else (existing or {}).get("strict_grounding", True)) else 0,
                    1 if (data.get("record_calls") if data.get("record_calls") is not None else (existing or {}).get("record_calls", False)) else 0,
                    int(data.get("max_duration_sec") or (existing or {}).get("max_duration_sec") or 600),
                    (data.get("webhook_url") if data.get("webhook_url") is not None else (existing or {}).get("webhook_url") or "").strip(),
                    json.dumps(data.get("custom_tools") if data.get("custom_tools") is not None else (existing or {}).get("custom_tools") or [], ensure_ascii=False),
                    is_default,
                    (existing or {}).get("created_at") or now,
                    now,
                ),
            )
        return self.get_agent(agent_id)

    def delete_agent(self, agent_id: str) -> bool:
        if agent_id == "riya_fuerte":
            return False
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM agents WHERE agent_id = ?", (agent_id,))
            return cur.rowcount > 0

    # ── Dynamic Knowledge Base ───────────────────────────────────────────────
    def list_kb_docs(self) -> List[Dict]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM kb_documents ORDER BY updated_at DESC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                try:
                    kws = json.loads(d.pop("keywords_json", "[]") or "[]")
                except Exception:
                    kws = []
                    d.pop("keywords_json", None)
                d["id"] = d["doc_id"]
                d["keywords"] = kws
                out.append(d)
            return out

    def upsert_kb_doc(self, data: Dict) -> Dict:
        now = utc_now_iso()
        doc_id = (data.get("doc_id") or data.get("id") or f"custom_{uuid.uuid4().hex[:8]}").strip()
        kws = data.get("keywords") or []
        if isinstance(kws, str):
            kws = [k.strip() for k in kws.split(",") if k.strip()]
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO kb_documents (doc_id, title, category, keywords_json, content_en, content_hi, source_url, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    title=excluded.title,
                    category=excluded.category,
                    keywords_json=excluded.keywords_json,
                    content_en=excluded.content_en,
                    content_hi=excluded.content_hi,
                    source_url=excluded.source_url,
                    updated_at=excluded.updated_at
                """,
                (
                    doc_id,
                    (data.get("title") or "Custom Knowledge").strip(),
                    (data.get("category") or "custom").strip(),
                    json.dumps(kws, ensure_ascii=False),
                    (data.get("content_en") or "").strip(),
                    (data.get("content_hi") or data.get("content_en") or "").strip(),
                    (data.get("source_url") or "").strip(),
                    now,
                    now,
                ),
            )
        return next((d for d in self.list_kb_docs() if d["doc_id"] == doc_id), {})

    def delete_kb_doc(self, doc_id: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM kb_documents WHERE doc_id = ?", (doc_id,))
            return cur.rowcount > 0

    # ── Campaigns ────────────────────────────────────────────────────────────
    def list_campaigns(self) -> List[Dict]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM campaigns ORDER BY updated_at DESC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                for src, dst in [("lead_ids_json", "lead_ids"), ("results_json", "results")]:
                    try:
                        d[dst] = json.loads(d.pop(src, "[]") or "[]")
                    except Exception:
                        d[dst] = []
                        d.pop(src, None)
                out.append(d)
            return out

    def get_campaign(self, campaign_id: str) -> Optional[Dict]:
        return next((c for c in self.list_campaigns() if c["campaign_id"] == campaign_id), None)

    def create_campaign(self, data: Dict) -> Dict:
        now = utc_now_iso()
        cid = data.get("campaign_id") or f"camp_{uuid.uuid4().hex[:8]}"
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO campaigns (
                    campaign_id, name, agent_id, channel, status, lead_ids_json,
                    window_start_hour, window_end_hour, max_retries, concurrency,
                    results_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cid,
                    (data.get("name") or "Outbound Campaign").strip(),
                    (data.get("agent_id") or "riya_fuerte").strip(),
                    (data.get("channel") or "crm-1click-demo").strip(),
                    "draft",
                    json.dumps(data.get("lead_ids") or []),
                    int(data.get("window_start_hour", 9)),
                    int(data.get("window_end_hour", 21)),
                    int(data.get("max_retries", 2)),
                    int(data.get("concurrency", 1)),
                    json.dumps([]),
                    now,
                    now,
                ),
            )
        return self.get_campaign(cid)  # type: ignore[return-value]

    def update_campaign(self, campaign_id: str, **fields) -> Optional[Dict]:
        if "lead_ids" in fields:
            fields["lead_ids_json"] = json.dumps(fields.pop("lead_ids"))
        if "results" in fields:
            fields["results_json"] = json.dumps(fields.pop("results"), ensure_ascii=False)
        fields["updated_at"] = utc_now_iso()
        cols = ", ".join(f"{k} = ?" for k in fields.keys())
        vals = list(fields.values()) + [campaign_id]
        with self._conn() as conn:
            conn.execute(f"UPDATE campaigns SET {cols} WHERE campaign_id = ?", vals)
        return self.get_campaign(campaign_id)

    # ── Appointments ─────────────────────────────────────────────────────────
    def list_appointments(self) -> List[Dict]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM appointments ORDER BY created_at DESC LIMIT 100").fetchall()
            return [dict(r) for r in rows]

    def create_appointment(self, data: Dict) -> Dict:
        aid = f"apt_{uuid.uuid4().hex[:8]}"
        now = utc_now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO appointments (appointment_id, call_id, lead_id, name, phone, company, requested_slot, topic, notes, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    aid,
                    data.get("call_id", ""),
                    data.get("lead_id", ""),
                    data.get("name", ""),
                    data.get("phone", ""),
                    data.get("company", ""),
                    data.get("requested_slot", "Next available slot"),
                    data.get("topic", "Fuerte Developers Demo"),
                    data.get("notes", ""),
                    data.get("status", "pending"),
                    now,
                ),
            )
        return {"appointment_id": aid, **data, "status": data.get("status", "pending"), "created_at": now}

    # ── DND / Opt-out List ───────────────────────────────────────────────────
    def is_dnd(self, phone: str) -> bool:
        if not phone:
            return False
        with self._conn() as conn:
            row = conn.execute("SELECT 1 FROM dnd_list WHERE phone = ?", (phone.strip(),)).fetchone()
            return bool(row)

    def add_dnd(self, phone: str, reason: str = "caller_opt_out", source_call_id: str = "") -> Dict:
        p = (phone or "").strip()
        now = utc_now_iso()
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO dnd_list (phone, reason, source_call_id, created_at) VALUES (?, ?, ?, ?)",
                (p, reason, source_call_id, now),
            )
            conn.execute("UPDATE leads SET dnd = 1, updated_at = ? WHERE phone = ?", (now, p))
        return {"phone": p, "reason": reason, "source_call_id": source_call_id, "created_at": now}

    def remove_dnd(self, phone: str) -> bool:
        p = (phone or "").strip()
        now = utc_now_iso()
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM dnd_list WHERE phone = ?", (p,))
            conn.execute("UPDATE leads SET dnd = 0, updated_at = ? WHERE phone = ?", (now, p))
            return cur.rowcount > 0

    def list_dnd(self) -> List[Dict]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM dnd_list ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]

    # ── Calls ────────────────────────────────────────────────────────────────
    def create_call(self, data: Dict) -> Dict:
        call_id = data.get("call_id") or f"call_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO calls (
                    call_id, lead_id, name, phone, company, previous_summary, notes,
                    language, engine, channel, status, transcript_json,
                    webhook_url, webhook_status, started_at,
                    agent_id, campaign_id, dynamic_vars_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    call_id,
                    data.get("lead_id", ""),
                    data.get("name", ""),
                    data.get("phone", ""),
                    data.get("company", ""),
                    data.get("previous_summary", ""),
                    data.get("notes", ""),
                    data.get("language", "en"),
                    data.get("engine", "self-hosted-local"),
                    data.get("channel", "crm-api"),
                    data.get("status", "in_progress"),
                    json.dumps(data.get("transcript", []), ensure_ascii=False),
                    data.get("webhook_url", ""),
                    "pending" if data.get("webhook_url") else "none",
                    now,
                    data.get("agent_id", "riya_fuerte"),
                    data.get("campaign_id", ""),
                    json.dumps(data.get("dynamic_variables") or {}, ensure_ascii=False),
                ),
            )
        return self.get_call(call_id)  # type: ignore[return-value]

    def get_call(self, call_id: str) -> Optional[Dict]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM calls WHERE call_id = ?", (call_id,)).fetchone()
            return self._hydrate_call(row) if row else None

    def list_calls(self, limit: int = 100) -> List[Dict]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM calls ORDER BY started_at DESC LIMIT ?", (limit,)).fetchall()
            return [self._hydrate_call(r) for r in rows]

    def update_call(self, call_id: str, **fields) -> Optional[Dict]:
        if "transcript" in fields:
            fields["transcript_json"] = json.dumps(fields.pop("transcript"), ensure_ascii=False)
        if "action_items" in fields:
            fields["action_items_json"] = json.dumps(fields.pop("action_items"), ensure_ascii=False)
        if "extracted_fields" in fields:
            fields["extracted_json"] = json.dumps(fields.pop("extracted_fields"), ensure_ascii=False)
        if "dynamic_variables" in fields:
            fields["dynamic_vars_json"] = json.dumps(fields.pop("dynamic_variables"), ensure_ascii=False)
        if not fields:
            return self.get_call(call_id)
        cols = ", ".join(f"{k} = ?" for k in fields.keys())
        vals = list(fields.values()) + [call_id]
        with self._conn() as conn:
            conn.execute(f"UPDATE calls SET {cols} WHERE call_id = ?", vals)
        return self.get_call(call_id)

    # ── Webhooks ─────────────────────────────────────────────────────────────
    def sign_payload(self, secret: str, payload_str: str) -> str:
        return hmac.new(secret.encode("utf-8"), payload_str.encode("utf-8"), hashlib.sha256).hexdigest()

    def log_webhook(self, call_id: str, lead_id: str, target_url: str, payload: Dict, signature: str, http_status: int = 0, error: str = "") -> Dict:
        wid = f"wh_{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO webhook_logs (id, call_id, lead_id, target_url, payload_json, signature, http_status, error, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (wid, call_id, lead_id, target_url, json.dumps(payload, ensure_ascii=False), signature, http_status, error, now),
            )
        return {"id": wid, "call_id": call_id, "lead_id": lead_id, "target_url": target_url, "http_status": http_status, "error": error, "created_at": now}

    def get_webhook_log(self, webhook_id: str) -> Optional[Dict]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM webhook_logs WHERE id = ?", (webhook_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            try:
                d["payload"] = json.loads(d.pop("payload_json") or "{}")
            except Exception:
                d["payload"] = {}
                d.pop("payload_json", None)
            return d

    def list_webhook_logs(self, limit: int = 50) -> List[Dict]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM webhook_logs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                try:
                    d["payload"] = json.loads(d.pop("payload_json") or "{}")
                except Exception:
                    d["payload"] = {}
                    d.pop("payload_json", None)
                out.append(d)
            return out

    # ── Analytics (Ravan.ai Agni Dashboard KPIs) ─────────────────────────────
    def dashboard_metrics(self, rag_kb_count: int = 0) -> Dict:
        calls = self.list_calls(limit=500)
        leads = self.list_leads()
        webhooks = self.list_webhook_logs(limit=200)
        total = len(calls)
        completed = sum(1 for c in calls if c.get("status") == "completed")
        failed = sum(1 for c in calls if c.get("status") == "failed")
        total_sec = sum(int(c.get("duration_sec") or 0) for c in calls)
        avg_sec = round(total_sec / completed, 1) if completed else 0.0
        sentiment_counts = Counter(c.get("sentiment") or "neutral" for c in calls)
        disposition_counts = Counter(c.get("disposition") or c.get("outcome") or c.get("status") for c in calls)
        qualified = sum(1 for c in calls if c.get("outcome") == "DEMO_OR_CALLBACK_REQUESTED" or c.get("disposition") in {"demo_booked", "callback_requested", "qualified_lead"})
        demo_booked = sum(1 for c in calls if c.get("disposition") == "demo_booked")
        day_counts = Counter((c.get("started_at") or "")[:10] for c in calls if c.get("started_at"))
        return {
            "total_calls": total,
            "completed_calls": completed,
            "failed_calls": failed,
            "in_progress_calls": sum(1 for c in calls if c.get("status") == "in_progress"),
            "total_minutes": round(total_sec / 60.0, 2),
            "avg_duration_sec": avg_sec,
            "success_rate_pct": round((completed / total) * 100.0, 1) if total else 0.0,
            "qualified_count": qualified,
            "demo_booked_count": demo_booked,
            "sentiment_counts": dict(sentiment_counts),
            "disposition_counts": dict(disposition_counts),
            "total_leads": len(leads),
            "dnd_count": len(self.list_dnd()),
            "appointments_count": len(self.list_appointments()),
            "campaigns_count": len(self.list_campaigns()),
            "agents_count": len(self.list_agents()),
            "kb_count": rag_kb_count,
            "webhook_delivered_count": sum(1 for w in webhooks if 200 <= int(w.get("http_status") or 0) < 300),
            "webhook_failed_count": sum(1 for w in webhooks if not (200 <= int(w.get("http_status") or 0) < 300)),
            "daily_volume": sorted([{"date": k, "calls": v} for k, v in day_counts.items()])[-14:],
        }
