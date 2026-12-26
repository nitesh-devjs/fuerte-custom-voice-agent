"""Twilio-Free Asterisk AudioSocket Bridge (TCP port 9092).

Connects ANY Indian SIP Trunk (Tata Tele / Airtel / Jio / Exotel / Vobiz) via Asterisk
directly into our self-hosted Silero VAD + Faster-Whisper + Local Qwen/Llama + Piper TTS pipeline.

Asterisk AudioSocket Binary Framing:
  [1 byte type] [2 bytes big-endian payload length] [payload bytes]
  Types:
    0x00 = Terminate / Hangup
    0x01 = UUID (16 bytes call ID)
    0x03 = DTMF digit (1 byte ASCII)
    0x10 = Signed-linear 16-bit 8kHz mono PCM audio
    0xff = Error
"""

import asyncio
import struct
import uuid
from typing import Callable, Optional

import config

TYPE_HANGUP = 0x00
TYPE_UUID = 0x01
TYPE_DTMF = 0x03
TYPE_AUDIO = 0x10
TYPE_ERROR = 0xFF


def encode_frame(msg_type: int, payload: bytes = b"") -> bytes:
    return struct.pack(">BH", msg_type, len(payload)) + payload


def decode_header(header: bytes):
    if len(header) != 3:
        raise ValueError("AudioSocket header must be 3 bytes")
    return struct.unpack(">BH", header)


def upsample_8k_to_16k_pcm16(pcm8k: bytes) -> bytes:
    count = len(pcm8k) // 2
    if count == 0:
        return b""
    samples = struct.unpack(f"<{count}h", pcm8k)
    out = []
    for i, s in enumerate(samples):
        nxt = samples[i + 1] if i + 1 < count else s
        out.append(s)
        out.append((s + nxt) // 2)
    return struct.pack(f"<{len(out)}h", *out)


def downsample_16k_to_8k_pcm16(pcm16k: bytes) -> bytes:
    count = len(pcm16k) // 2
    if count < 2:
        return pcm16k
    samples = struct.unpack(f"<{count}h", pcm16k)
    out = [(samples[i] + samples[i + 1]) // 2 for i in range(0, count - 1, 2)]
    return struct.pack(f"<{len(out)}h", *out)


class AudioSocketServer:
    def __init__(self, voice_pipeline, llm_engine, crm_store, on_hangup: Optional[Callable] = None):
        self.voice = voice_pipeline
        self.llm = llm_engine
        self.store = crm_store
        self.on_hangup = on_hangup
        self._server: Optional[asyncio.AbstractServer] = None

    async def handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        call_uuid = f"sip_{uuid.uuid4().hex[:10]}"
        audio_buffer = bytearray()
        history = []
        current_lang = config.DEFAULT_LANGUAGE
        lead_context = {"name": "Caller", "phone": "SIP Caller", "company": "", "previous_summary": ""}
        silence_frames = 0
        # 20ms at 8kHz PCM16 = 320 bytes -> ~1.0s silence triggers STT turn
        SILENCE_RMS_THRESHOLD = 350
        SILENCE_TURN_FRAMES = 45

        try:
            while True:
                header = await reader.readexactly(3)
                msg_type, length = decode_header(header)
                payload = await reader.readexactly(length) if length > 0 else b""

                if msg_type == TYPE_UUID and len(payload) == 16:
                    call_uuid = str(uuid.UUID(bytes=payload))
                    existing = self.store.get_call(call_uuid)
                    if existing:
                        lead_context = existing
                        current_lang = existing.get("language") or "en"
                    else:
                        self.store.create_call({
                            "call_id": call_uuid,
                            "phone": "SIP-Inbound",
                            "channel": "asterisk-sip",
                            "engine": "self-hosted-local",
                            "language": current_lang,
                        })
                    greeting, current_lang = self.llm.build_opening_greeting(lead_context)
                    history.append({"role": "assistant", "content": greeting})
                    self.store.update_call(call_uuid, transcript=history)
                    await self._speak(writer, greeting, current_lang)
                    continue

                if msg_type == TYPE_HANGUP or msg_type == TYPE_ERROR:
                    break

                if msg_type == TYPE_DTMF and payload:
                    digit = payload.decode("ascii", errors="ignore")
                    if digit == "2":
                        current_lang = "hi"
                        await self._speak(writer, "हिंदी भाषा चुन ली गई है। बताइए मैं क्या मदद कर सकती हूँ?", "hi")
                    elif digit == "1":
                        current_lang = "en"
                        await self._speak(writer, "Switched to English. How can I assist you?", "en")
                    continue

                if msg_type == TYPE_AUDIO and payload:
                    audio_buffer.extend(payload)
                    # Simple RMS energy check to detect end-of-utterance when Silero VAD isn't loaded
                    cnt = len(payload) // 2
                    if cnt > 0:
                        samples = struct.unpack(f"<{cnt}h", payload[: cnt * 2])
                        rms = (sum(s * s for s in samples) / cnt) ** 0.5
                        if rms < SILENCE_RMS_THRESHOLD:
                            silence_frames += 1
                        else:
                            silence_frames = 0

                    if silence_frames >= SILENCE_TURN_FRAMES and len(audio_buffer) >= 16000:
                        utterance_16k = upsample_8k_to_16k_pcm16(bytes(audio_buffer))
                        audio_buffer.clear()
                        silence_frames = 0
                        stt = await asyncio.to_thread(self.voice.transcribe_pcm16, utterance_16k, 16000, None)
                        user_text = (stt.get("text") or "").strip()
                        if user_text:
                            history.append({"role": "user", "content": user_text})
                            ans = await asyncio.to_thread(self.llm.generate_reply, user_text, history, lead_context, current_lang)
                            current_lang = ans["language"]
                            history.append({"role": "assistant", "content": ans["reply"]})
                            self.store.update_call(call_uuid, transcript=history, language=current_lang)
                            await self._speak(writer, ans["reply"], current_lang)

        except (asyncio.IncompleteReadError, ConnectionResetError):
            pass
        finally:
            try:
                summary_data = self.llm.summarize_call(lead_context, history)
                self.store.update_call(call_uuid, status="completed", transcript=history, **summary_data)
                if self.on_hangup:
                    self.on_hangup(call_uuid)
            except Exception:
                pass
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def _speak(self, writer: asyncio.StreamWriter, text: str, language: str) -> None:
        wav_bytes = await asyncio.to_thread(self.voice.synthesize_wav, text, language)
        if not wav_bytes or len(wav_bytes) <= 44:
            return
        pcm16k = wav_bytes[44:]  # Skip standard 44-byte WAV header
        pcm8k = downsample_16k_to_8k_pcm16(pcm16k)
        chunk_size = 320  # 20ms at 8kHz mono PCM16
        for i in range(0, len(pcm8k), chunk_size):
            writer.write(encode_frame(TYPE_AUDIO, pcm8k[i : i + chunk_size]))
            await writer.drain()
            await asyncio.sleep(0.018)

    async def start(self) -> None:
        self._server = await asyncio.start_server(self.handle_client, config.AUDIOSOCKET_HOST, config.AUDIOSOCKET_PORT)
        print(f"Asterisk AudioSocket SIP Bridge listening on {config.AUDIOSOCKET_HOST}:{config.AUDIOSOCKET_PORT}")

    async def close(self) -> None:
        if self._server:
            self._server.close()
            await self._server.wait_closed()
