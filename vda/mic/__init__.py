"""Microphone with voice activity detection: stops recording when the speaker stops talking."""
from pathlib import Path

import streamlit.components.v1 as components

_mic = components.declare_component("vad_mic", path=str(Path(__file__).parent))


def vad_mic(key: str = "mic", silence_ms: int = 1800, autostart_ms: int = -1, turn: int = 0):
    """Returns {"id", "wav" (base64 16 kHz WAV), "trailing_silence_ms"} or None.

    autostart_ms >= 0 starts listening by itself after that delay (once per `turn`).
    """
    return _mic(silence_ms=silence_ms, max_ms=15000, no_speech_ms=6000, autostart_ms=autostart_ms,
                turn=turn, key=key, default=None)
