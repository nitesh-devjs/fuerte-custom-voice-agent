"""Self-hosted Real-Time Voice Pipeline (Silero VAD + Faster-Whisper STT + Piper TTS).

Zero paid speech APIs. Gracefully reports availability on CPU-only dev laptops and
auto-activates full streaming inference on GPU servers (see requirements-gpu.txt).
"""

import io
import os
import wave
from pathlib import Path
from typing import Dict, Optional

import config


class SelfHostedVoicePipeline:
    def __init__(self):
        self._vad_model = None
        self._whisper_model = None
        self._piper_en = None
        self._piper_hi = None

    def capabilities(self) -> Dict:
        def _has_module(name: str) -> bool:
            try:
                __import__(name)
                return True
            except ImportError:
                return False

        has_torch = _has_module("torch")
        has_cuda = False
        if has_torch:
            try:
                import torch  # type: ignore
                has_cuda = bool(torch.cuda.is_available())
            except Exception:
                has_cuda = False

        return {
            "vad": {"engine": "silero-vad", "installed": has_torch and _has_module("silero_vad")},
            "stt": {"engine": "faster-whisper", "model": config.WHISPER_MODEL, "installed": _has_module("faster_whisper")},
            "tts": {
                "engine": "piper-tts",
                "installed": _has_module("piper"),
                "voice_en_ready": bool(config.PIPER_VOICE_EN and Path(config.PIPER_VOICE_EN).exists()),
                "voice_hi_ready": bool(config.PIPER_VOICE_HI and Path(config.PIPER_VOICE_HI).exists()),
            },
            "gpu_cuda_available": has_cuda,
            "mode": "gpu_ready" if has_cuda else "cpu_dev_mode",
        }

    def _ensure_whisper(self):
        if self._whisper_model is None:
            from faster_whisper import WhisperModel  # type: ignore
            self._whisper_model = WhisperModel(
                config.WHISPER_MODEL,
                device=config.WHISPER_DEVICE,
                compute_type=config.WHISPER_COMPUTE_TYPE,
            )
        return self._whisper_model

    def transcribe_pcm16(self, pcm16_bytes: bytes, sample_rate: int = 16000, language: Optional[str] = None) -> Dict:
        """Transcribe raw 16-bit mono PCM bytes using local Faster-Whisper."""
        if not pcm16_bytes:
            return {"text": "", "language": language or "en", "ok": True}

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm16_bytes)
        buf.seek(0)

        try:
            model = self._ensure_whisper()
            segments, info = model.transcribe(buf, language=language, vad_filter=True, beam_size=1)
            text = " ".join(seg.text.strip() for seg in segments).strip()
            return {"text": text, "language": info.language or language or "en", "ok": True}
        except ImportError:
            return {"text": "", "language": language or "en", "ok": False, "error": "faster-whisper not installed (pip install -r requirements-gpu.txt on GPU server)"}
        except Exception as e:
            return {"text": "", "language": language or "en", "ok": False, "error": str(e)}

    def synthesize_wav(self, text: str, language: str = "en") -> Optional[bytes]:
        """Synthesize text into 16kHz mono WAV bytes using local Piper TTS."""
        voice_path = config.PIPER_VOICE_HI if language == "hi" else config.PIPER_VOICE_EN
        if not voice_path or not os.path.exists(voice_path):
            return None
        try:
            from piper import PiperVoice  # type: ignore
            if language == "hi":
                if self._piper_hi is None:
                    self._piper_hi = PiperVoice.load(voice_path)
                voice = self._piper_hi
            else:
                if self._piper_en is None:
                    self._piper_en = PiperVoice.load(voice_path)
                voice = self._piper_en

            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                voice.synthesize(text, wf)
            return buf.getvalue()
        except Exception:
            return None
