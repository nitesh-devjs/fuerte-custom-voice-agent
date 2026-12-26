# Twilio-Free Indian SIP Trunk Setup (Asterisk + AudioSocket)

1. Purchase an **Indian SIP Trunk / DID number** on company GST/KYC (e.g., Tata Tele, Airtel, Jio, Exotel, or Vobiz).
2. Install **Asterisk 20+** on your Linux GPU server (with `res_audiosocket` enabled).
3. Copy `pjsip.conf` and `extensions.conf` to `/etc/asterisk/` and replace `YOUR_SIP_DOMAIN_HERE`, `YOUR_SIP_USERNAME`, `YOUR_SIP_PASSWORD`.
4. Reload Asterisk: `asterisk -rx "core reload"` and verify registration: `asterisk -rx "pjsip show registrations"`.
5. Run our FastAPI + AudioSocket server (`python -m uvicorn app:app --host 0.0.0.0 --port 8080`).
6. Every inbound or CRM-triggered outbound call streams raw 8kHz PCM16 straight to **`asterisk_bridge.py` (`TCP :9092`)** — **zero Twilio fees!**
