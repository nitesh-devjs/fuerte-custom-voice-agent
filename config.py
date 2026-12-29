"""Environment-driven configuration for the Fuerte Self-Hosted Voice AI Calling Agent.

Zero 3rd-party LLM API keys (no Gemini, Groq, OpenAI, Ravan) and zero Twilio required.
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


_load_dotenv(BASE_DIR / ".env")

# Server settings
HOST = os.getenv("AGENT_HOST", "127.0.0.1")
PORT = int(os.getenv("AGENT_PORT", "8080"))

# Self-hosted Local LLM settings (Ollama or vLLM / llama.cpp — strictly local/self-hosted)
LLM_BACKEND = os.getenv("LLM_BACKEND", "ollama").lower()  # ollama | openai_local | fallback
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY", "")
LOCAL_VLLM_URL = os.getenv("LOCAL_VLLM_URL", "http://127.0.0.1:8000/v1").rstrip("/")
LOCAL_VLLM_MODEL = os.getenv("LOCAL_VLLM_MODEL", "fuerte-qwen2.5-7b")
LLM_TIMEOUT_SEC = float(os.getenv("LLM_TIMEOUT_SEC", "12"))

# Self-hosted Speech pipeline settings
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "auto")  # auto | cuda | cpu
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
PIPER_VOICE_EN = os.getenv("PIPER_VOICE_EN", "")
PIPER_VOICE_HI = os.getenv("PIPER_VOICE_HI", "")
VAD_THRESHOLD = float(os.getenv("VAD_THRESHOLD", "0.5"))

# Natural Neural TTS settings (100% self-hosted GPU TTS preferred; edge-tts zero-GPU fallback)
SELF_HOSTED_TTS_URL = os.getenv("SELF_HOSTED_TTS_URL", "").rstrip("/")
SELF_HOSTED_TTS_API_KEY = os.getenv("SELF_HOSTED_TTS_API_KEY", "")
EDGE_TTS_VOICE_EN = os.getenv("EDGE_TTS_VOICE_EN", "en-IN-NeerjaExpressiveNeural")
EDGE_TTS_VOICE_HI = os.getenv("EDGE_TTS_VOICE_HI", "hi-IN-SwaraNeural")
TTS_TWILIO_PLAY = os.getenv("TTS_TWILIO_PLAY", "false").lower() == "true"
AUTO_ADD_IN_COUNTRY_CODE = os.getenv("AUTO_ADD_IN_COUNTRY_CODE", "true").lower() == "true"

# Twilio-free Asterisk AudioSocket SIP bridge (for future Indian SIP Trunk)
AUDIOSOCKET_HOST = os.getenv("AUDIOSOCKET_HOST", "0.0.0.0")
AUDIOSOCKET_PORT = int(os.getenv("AUDIOSOCKET_PORT", "9092"))

# Twilio Telephony (temporary approved carrier — zero Gemini/Groq/OpenAI!)
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID", "")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN", "")
TWILIO_PHONE_NUMBER = os.getenv("TWILIO_PHONE_NUMBER", "")  # Single E.164 or comma-separated Trial pool fallback
TWILIO_FROM_MAP = os.getenv("TWILIO_FROM_MAP", "").strip()  # Optional JSON {"+9188...":"+1737..."}
TRANSFER_PHONE_NUMBER = os.getenv("TRANSFER_PHONE_NUMBER", "").strip()  # Optional human transfer <Dial> target
RECORD_CALLS = os.getenv("RECORD_CALLS", "false").lower() == "true"
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "").rstrip("/")  # e.g. https://xxxx.onrender.com
TWILIO_MODE = os.getenv("TWILIO_MODE", "gather").lower()  # gather (Trial-safe) | stream (Paid Twilio)

# Ravan.ai-style guardrails & campaign window (IST)
STRICT_KB_GROUNDING = os.getenv("STRICT_KB_GROUNDING", "true").lower() == "true"
MIN_STT_CONFIDENCE = float(os.getenv("MIN_STT_CONFIDENCE", "0.42"))
CAMPAIGN_WINDOW_START_HOUR = int(os.getenv("CAMPAIGN_WINDOW_START_HOUR", "9"))
CAMPAIGN_WINDOW_END_HOUR = int(os.getenv("CAMPAIGN_WINDOW_END_HOUR", "21"))

# Storage & CRM Webhook security
DB_PATH = Path(os.getenv("DB_PATH", str(DATA_DIR / "agent.db")))
KB_PATH = Path(os.getenv("KB_PATH", str(DATA_DIR / "fuerte_kb.json")))
WEBHOOK_SECRET = os.getenv("CRM_WEBHOOK_SECRET", "change-me-in-production")
WEBHOOK_TIMEOUT_SEC = float(os.getenv("WEBHOOK_TIMEOUT_SEC", "8"))
CRM_API_KEY = os.getenv("CRM_API_KEY", "")  # Optional: enforce X-CRM-Key header in production

# Assistant identity
ASSISTANT_NAME = os.getenv("ASSISTANT_NAME", "Riya")
COMPANY_NAME = os.getenv("COMPANY_NAME", "Fuerte Developers Pvt. Ltd.")
DEFAULT_LANGUAGE = os.getenv("DEFAULT_LANGUAGE", "en")

# Optional 24/7 free-tier open-weight backup (Cloudflare Workers AI — NO Gemini/Groq/OpenAI, NO credit card)
CF_ACCOUNT_ID = os.getenv("CF_ACCOUNT_ID", "").strip()
CF_API_TOKEN = os.getenv("CF_API_TOKEN", "").strip()
CF_AI_MODEL = os.getenv("CF_AI_MODEL", "@cf/meta/llama-3.1-8b-instruct-fast").strip()
CF_AI_FALLBACK_MODEL = os.getenv("CF_AI_FALLBACK_MODEL", "@cf/meta/llama-3.1-8b-instruct").strip()
CF_TTS_ENABLED = os.getenv("CF_TTS_ENABLED", "false").lower() == "true"
CF_TTS_MODEL = os.getenv("CF_TTS_MODEL", "@cf/deepgram/aura-1").strip()
CF_TTS_SPEAKER = os.getenv("CF_TTS_SPEAKER", "luna").strip()
