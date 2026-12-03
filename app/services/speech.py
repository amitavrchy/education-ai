"""Text-to-speech with Gemini's TTS models (WAV out). Bangla voices are missing on most browsers and
many phones, so the apps play this audio instead of the device voice."""

from __future__ import annotations

import base64
import io
import re
import struct
import wave

import httpx

from app import usage_log
from app.config import Settings
from app.gemini import api_keys, key_failed
from app.llm import LLMError
from app.schemas import SpeechRequest, SpeechResult

BASE = "https://generativelanguage.googleapis.com/v1beta"
# Prebuilt Gemini voices: a warm female and a calm male teacher voice.
VOICES = {"female": "Kore", "male": "Charon"}


def wav_from_pcm(pcm: bytes, rate: int = 24_000) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return out.getvalue()


def silent_wav(seconds: float = 0.5, rate: int = 24_000) -> bytes:
    return wav_from_pcm(struct.pack(f"<{int(rate * seconds)}h", *([0] * int(rate * seconds))), rate)


def _clean(text: str) -> str:
    """Speakable text: no Markdown or LaTeX markers."""
    text = re.sub(r"\$\$?([^$]+)\$\$?", r"\1", text)
    text = re.sub(r"[*_#>`]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


async def synthesize(settings: Settings, client: httpx.AsyncClient | None, req: SpeechRequest) -> SpeechResult:
    keys = api_keys(settings)
    if settings.ai_llm != "gemini" or not keys:
        return SpeechResult(
            media_type="audio/wav", data=base64.b64encode(silent_wav()).decode(), simulated=True, model="mock"
        )
    body = {
        "contents": [{"parts": [{"text": _clean(req.text)}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": VOICES[req.voice]}}},
        },
    }
    http = client or httpx.AsyncClient(timeout=settings.gemini_timeout_s)
    last = "UPSTREAM_ERROR"
    try:
        # Each TTS model has its own free-tier quota: fall through them on rate limits/errors.
        for model in [m.strip() for m in settings.gemini_tts_models.split(",") if m.strip()]:
            res = None
            for i, key in enumerate(keys):  # backup key on 401/403/429
                try:
                    res = await http.post(
                        f"{BASE}/models/{model}:generateContent",
                        headers={"x-goog-api-key": key, "content-type": "application/json"},
                        json=body,
                    )
                except httpx.HTTPError:
                    res = None
                    break
                if not key_failed(res) or i == len(keys) - 1:
                    break
            if res is None:
                last = "UPSTREAM_UNAVAILABLE"
                continue
            if res.status_code >= 400:
                last = "UPSTREAM_RATE_LIMITED" if res.status_code == 429 else "UPSTREAM_ERROR"
                continue
            parts = ((res.json().get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
            inline = next((p.get("inlineData") for p in parts if p.get("inlineData")), None)
            if not inline:
                continue
            raw = base64.b64decode(inline["data"])
            mime = inline.get("mimeType", "").lower()
            if not raw.startswith(b"RIFF"):
                rate = int(m.group(1)) if (m := re.search(r"rate=(\d+)", mime)) else 24_000
                raw = wav_from_pcm(raw, rate)
            # 16-bit mono WAV: bytes after the 44-byte header / (2 × sample rate) = seconds.
            rate = int.from_bytes(raw[24:28], "little") or 24_000
            usage_log.record(model, len(req.text), 0, round((len(raw) - 44) / (2 * rate), 2))
            return SpeechResult(
                media_type="audio/wav", data=base64.b64encode(raw).decode(), simulated=False, model=model
            )
    finally:
        if client is None:
            await http.aclose()
    raise LLMError(last, 429 if last == "UPSTREAM_RATE_LIMITED" else 503)
