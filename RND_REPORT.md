# R&D Report — Fuerte Self-Hosted AI Calling Agent
**Zero 3rd-Party LLM APIs · Zero Twilio · Universal 1-Click CRM Integration**

## 1. Executive Summary
This standalone package delivers Fuerte Developers' **100% self-hosted AI calling agent** with:
- **Zero Gemini / Groq / OpenAI / Ravan APIs** (local `Ollama` / `vLLM` running `Qwen2.5` + local BM25 RAG + QLoRA fine-tuning pipeline).
- **Zero Twilio** (production Asterisk `AudioSocket` binary bridge on TCP `:9092` ready for any Indian SIP trunk).
- **Universal 1-Click CRM API** (`POST /api/crm/call-lead` loads lead details + previous conversation summary automatically — zero manual phone typing — and returns post-call summary, sentiment, outcome & transcript via **HMAC-SHA256 signed webhook**).

## 2. Architecture
```
[Any CRM: FD CRM / Zoho / HubSpot / Custom]
   |  1) Click "Call Lead" -> POST /api/crm/call-lead (no manual phone typing)
   v
[FastAPI Agent Server (:8080) + SQLite DB]
   |  2) Loads lead name, phone, previous conversation summary & notes
   v
[Telephony: Asterisk PJSIP + Indian SIP Trunk (NO Twilio)]
   |  3) Binary AudioSocket stream (8kHz PCM16 <-> 16kHz PCM16 on TCP :9092)
   v
[Self-Hosted AI Voice Pipeline (NO Gemini / Groq / OpenAI)]
   ├── VAD: Silero VAD (instant speech detection & barge-in)
   ├── STT: Faster-Whisper (English / Hindi / Gujarati)
   ├── LLM: Ollama / vLLM (Qwen2.5-7B LoRA fine-tuned + Fuerte RAG KB)
   └── TTS: Piper TTS (local English & Hindi voices)
   |
   v  4) On call end -> generates summary, sentiment, outcome
[HMAC-SHA256 Signed Webhook -> CRM Timeline]
```

## 3. Infrastructure Reality Check (Honest Hardware & Telecom Requirements)
| Component | Can run on 5.9 GB CPU laptop? | Production Requirement |
| --- | --- | --- |
| CRM APIs, SQLite, RAG, Webhook engine, Demo UI | **Yes (instant)** | Any Linux VPS (2 vCPU / 4 GB RAM) |
| QLoRA training + real-time `<1s` voice AI | **No** (5–15s CPU lag) | **1x Dedicated GPU Server** (NVIDIA L4 / A10G 24GB or RTX 4090) |
| Real Indian mobile PSTN calling (no Twilio) | **No** (telecom network required) | **1x Indian SIP Trunk / DID** on company KYC (Tata Tele / Airtel / Jio / Exotel / Vobiz) |

## 4. Estimated Monthly Infrastructure Comparison
- **Cloud API Stack (Twilio + Gemini/Groq + Ravan)**: Per-minute API + US carrier charges scale sharply with volume.
- **Self-Hosted GPU + Indian SIP Trunk**:
  - Dedicated GPU server (cloud L4 / A10G): fixed monthly rental (handles multiple concurrent calls).
  - Indian SIP Trunk + DID: low local per-minute telecom cost + full TRAI/DLT compliance.
  - LLM / STT / TTS / CRM API cost: **₹0 per token**.

## 5. CRM Integration Contract (For Snehil Sir's CRM Team)
Full interactive Swagger docs live at **`/docs`**.

- **Trigger 1-Click Call:** `POST /api/crm/call-lead`
  ```json
  {
    "lead_id": "FD-1001",
    "name": "Rahul Sharma",
    "phone": "+919825011223",
    "company": "Apex Retail Mart",
    "interested_in": "Billing Sphere POS",
    "previous_summary": "Asked for POS demo for 3 stores in Rajkot.",
    "webhook_url": "https://your-crm.example.com/webhooks/ai-call"
  }
  ```
- **Post-Call Webhook Received by CRM:** `POST <webhook_url>`
  - Header: `X-Fuerte-Signature: sha256=<hmac-hex>` (verified with `CRM_WEBHOOK_SECRET`)
  - Body: `call_id`, `lead_id`, `status`, `duration_sec`, `sentiment`, `outcome`, `conversation_summary`, `transcript`

## 6. How to Run Locally Right Now
```bash
pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8080
# Open http://127.0.0.1:8080/crm-demo and http://127.0.0.1:8080/docs
```

## 7. Next Steps for Production Rollout
1. Provision **1 Linux GPU server** (`NVIDIA L4 24GB` recommended) and run `docker compose up -d`.
2. Pull/load `Qwen2.5-7B-Instruct` or run `training/train_lora.py` on `training/fuerte_training_data.jsonl`.
3. Provision **1 Indian SIP Trunk** (company KYC) and drop credentials into `asterisk/pjsip.conf`.
4. Point FD CRM's "Call" button to `POST /api/crm/call-lead` and handle the signed `call.completed` webhook.
