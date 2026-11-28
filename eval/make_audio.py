"""Generate spoken versions of eval/questions.yaml with local Piper voices.

Three different voices (two American, one British) are rotated so the ASR sees
variety. Run:  python eval/make_audio.py
"""
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vda.speech import speak  # noqa: E402

ROOT = Path(__file__).resolve().parent
VOICES = ["models/en_US-ryan-medium.onnx", "models/en_GB-alan-medium.onnx", "models/en_US-lessac-medium.onnx"]


def main():
    qs = yaml.safe_load((ROOT / "questions.yaml").read_text())
    out = ROOT / "audio"
    out.mkdir(exist_ok=True)
    voices = [v for v in VOICES if Path(v).exists()] or VOICES[-1:]
    for i, q in enumerate(qs):
        texts = {q["id"]: q["text"]}
        if q.get("clarify_answer"):
            texts[q["id"] + "_answer"] = q["clarify_answer"]
        for key, text in texts.items():
            (out / f"{key}.wav").write_bytes(speak(text, voices[i % len(voices)]))
    print(f"Wrote {len(list(out.glob('*.wav')))} clips to {out} using {len(voices)} voice(s)")


if __name__ == "__main__":
    main()
