"""SQLite persistent store for CRM Leads, Call Sessions, Transcripts & Webhook Logs.

Includes HMAC-SHA256 webhook signing so any CRM can safely verify post-call updates.
"""

import hashlib
import hmac
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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
        self._seed_demo_leads()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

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
                """
            )

    def _seed_demo_leads(self) -> None:
        with self._conn() as conn:
            count = conn.execute("SELECT COUNT(*) FROM leads").fetchone()[0]
            if count > 0:
                return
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

    def list_leads(self) -> List[Dict]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM leads ORDER BY updated_at DESC").fetchall()
            return [dict(r) for r in rows]

    def get_lead(self, lead_id: str) -> Optional[Dict]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM leads WHERE lead_id = ?", (lead_id,)).fetchone()
            return dict(row) if row else None

    def upsert_lead(self, data: Dict) -> Dict:
        now = utc_now_iso()
        lead_id = data.get("lead_id") or f"LD-{uuid.uuid4().hex[:8].upper()}"
        existing = self.get_lead(lead_id)
        doc = {
            "lead_id": lead_id,
            "name": (data.get("name") or (existing or {}).get("name") or "CRM Lead").strip(),
            "phone": (data.get("phone") or (existing or {}).get("phone") or "").strip(),
            "company": (data.get("company") or (existing or {}).get("company") or "").strip(),
            "interested_in": (data.get("interested_in") or (existing or {}).get("interested_in") or "").strip(),
            "previous_summary": (data.get("previous_summary") or (existing or {}).get("previous_summary") or "").strip(),
            "notes": (data.get("notes") or (existing or {}).get("notes") or "").strip(),
            "language": (data.get("language") or (existing or {}).get("language") or "en").strip(),
            "crm_source": (data.get("crm_source") or (existing or {}).get("crm_source") or "External CRM").strip(),
            "status": (data.get("status") or (existing or {}).get("status") or "NEW").strip(),
            "created_at": (existing or {}).get("created_at") or now,
            "updated_at": now,
        }
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO leads (
                    lead_id, name, phone, company, interested_in,
                    previous_summary, notes, language, crm_source, status,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    updated_at=excluded.updated_at
                """,
                tuple(doc.values()),
            )
        return doc

    def create_call(self, data: Dict) -> Dict:
        call_id = data.get("call_id") or f"call_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        transcript = data.get("transcript", [])
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO calls (
                    call_id, lead_id, name, phone, company, previous_summary, notes,
                    language, engine, channel, status, transcript_json,
                    webhook_url, webhook_status, started_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    json.dumps(transcript, ensure_ascii=False),
                    data.get("webhook_url", ""),
                    "pending" if data.get("webhook_url") else "none",
                    now,
                ),
            )
        return self.get_call(call_id)  # type: ignore[return-value]

    def get_call(self, call_id: str) -> Optional[Dict]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM calls WHERE call_id = ?", (call_id,)).fetchone()
            if not row:
                return None
            doc = dict(row)
            try:
                doc["transcript"] = json.loads(doc.pop("transcript_json") or "[]")
            except Exception:
                doc["transcript"] = []
                doc.pop("transcript_json", None)
            return doc

    def list_calls(self, limit: int = 100) -> List[Dict]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM calls ORDER BY started_at DESC LIMIT ?", (limit,)).fetchall()
            out = []
            for r in rows:
                doc = dict(r)
                try:
                    doc["transcript"] = json.loads(doc.pop("transcript_json") or "[]")
                except Exception:
                    doc["transcript"] = []
                    doc.pop("transcript_json", None)
                out.append(doc)
            return out

    def update_call(self, call_id: str, **fields) -> Optional[Dict]:
        if "transcript" in fields:
            fields["transcript_json"] = json.dumps(fields.pop("transcript"), ensure_ascii=False)
        if not fields:
            return self.get_call(call_id)
        cols = ", ".join(f"{k} = ?" for k in fields.keys())
        vals = list(fields.values()) + [call_id]
        with self._conn() as conn:
            conn.execute(f"UPDATE calls SET {cols} WHERE call_id = ?", vals)
        return self.get_call(call_id)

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
