"""Local speech: faster-whisper for recognition, Piper for voice output. No speech API is used."""
from __future__ import annotations

import io
import time
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import settings


@lru_cache(maxsize=2)
def _whisper(model: str, device: str, compute: str):
    from faster_whisper import WhisperModel

    return WhisperModel(model, device=device, compute_type=compute)


def transcribe(audio: bytes | str | Path, hint: str = "") -> tuple[str, float]:
    """Return (text, seconds). `hint` lists domain words to bias recognition."""
    model = _whisper(settings.whisper_model, settings.whisper_device, settings.whisper_compute)
    data = audio if isinstance(audio, (bytes, bytearray)) else Path(audio).read_bytes()
    samples = decode_wav(data)
    t = time.perf_counter()
    segments, _ = model.transcribe(
        samples,
        language="en",
        beam_size=3,
        vad_filter=True,
        initial_prompt=(f"Business question about data. Names: {hint}." if hint else None),
        condition_on_previous_text=False,
    )
    text = " ".join(s.text.strip() for s in segments).strip()
    return text, time.perf_counter() - t


def decode_wav(data: bytes, rate: int = 16_000) -> np.ndarray:
    """WAV bytes -> mono float32 at 16 kHz, the format Whisper expects.

    We decode ourselves instead of letting faster-whisper call PyAV, because some
    PyAV versions reject the arguments faster-whisper passes (metadata_errors).
    """
    with wave.open(io.BytesIO(data)) as w:
        ch, width, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {width} bytes")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != rate and len(x):
        t_old = np.arange(len(x)) / sr
        t_new = np.arange(int(len(x) * rate / sr)) / rate
        x = np.interp(t_new, t_old, x).astype(np.float32)
    return x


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
