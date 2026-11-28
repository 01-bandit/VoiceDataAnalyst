import io
import wave

import numpy as np

from vda.speech import decode_wav


def _wav(sr, ch, seconds=1.0):
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(2)
        w.setframerate(sr)
        t = np.arange(int(sr * seconds)) / sr
        s = (np.sin(2 * np.pi * 440 * t) * 16000).astype("<i2")
        w.writeframes(np.repeat(s, ch).tobytes())
    return b.getvalue()


def test_decode_resamples_to_16k_mono():
    for sr, ch in [(48000, 2), (44100, 1), (22050, 1), (16000, 1)]:
        x = decode_wav(_wav(sr, ch))
        assert x.dtype == np.float32 and abs(len(x) - 16000) <= 1
        assert 0.45 < float(np.abs(x).max()) < 0.5
