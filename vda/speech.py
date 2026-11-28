"""Local speech: faster-whisper for recognition, Piper for voice output. No speech API is used."""
from __future__ import annotations

import io
import time
import wave
from functools import lru_cache
from pathlib import Path

from .config import settings


@lru_cache(maxsize=2)
def _whisper(model: str, device: str, compute: str):
    from faster_whisper import WhisperModel

    return WhisperModel(model, device=device, compute_type=compute)


def transcribe(audio: bytes | str | Path, hint: str = "") -> tuple[str, float]:
    """Return (text, seconds). `hint` lists domain words to bias recognition."""
    model = _whisper(settings.whisper_model, settings.whisper_device, settings.whisper_compute)
    src = io.BytesIO(audio) if isinstance(audio, (bytes, bytearray)) else str(audio)
    t = time.perf_counter()
    segments, _ = model.transcribe(
        src,
        language="en",
        beam_size=3,
        vad_filter=True,
        initial_prompt=(f"Business question about data. Names: {hint}." if hint else None),
        condition_on_previous_text=False,
    )
    text = " ".join(s.text.strip() for s in segments).strip()
    return text, time.perf_counter() - t


@lru_cache(maxsize=4)
def _voice(path: str):
    from piper import PiperVoice

    if not Path(path).exists():
        raise FileNotFoundError(f"Piper voice not found at {path}. Run: bash scripts/download_models.sh")
    return PiperVoice.load(path)


def speak(text: str, voice_path: str | None = None) -> bytes:
    """Synthesize `text` to WAV bytes."""
    voice = _voice(voice_path or settings.piper_voice)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        if hasattr(voice, "synthesize_wav"):      # piper-tts >= 1.3
            voice.synthesize_wav(text, w)
        else:                                      # piper-tts 1.2
            voice.synthesize(text, w)
    return buf.getvalue()


def concat_wavs(parts: list[bytes]) -> bytes:
    """Join WAV clips that share one format into a single clip."""
    if not parts:
        return b""
    out = io.BytesIO()
    with wave.open(io.BytesIO(parts[0])) as first:
        params = first.getparams()
    with wave.open(out, "wb") as w:
        w.setparams(params)
        for p in parts:
            with wave.open(io.BytesIO(p)) as r:
                w.writeframes(r.readframes(r.getnframes()))
    return out.getvalue()
