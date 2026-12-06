"""Generate the synthetic two-speaker lt/en test conversation used in the report.

Needs eSpeak NG on PATH (Linux: apt install espeak-ng; Windows: the espeak-ng .msi).

    python -m eval.make_synthetic samples/sintetinis.wav

Writes the wav and eval/labels/sintetinis.json + .txt (the hand labels for eval.eval).
The robotic voice is far from real speech: use it to see *kinds* of errors, not to
quote accuracy.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

LINES = [
    ("A", "lt", "lt+m3", 140, 40, "Labas, pradedame projekto susitikimą. Šiandien aptarsime sistemos architektūrą ir rizikas."),
    ("B", "en", "en-us+f3", 155, 70, "Hi everyone. I tested the speaker diarization module yesterday."),
    ("A", "lt", "lt+m3", 140, 40, "Puiku. Kokie buvo rezultatai?"),
    ("B", "en", "en-us+f3", 155, 70, "It works well on clean audio, but overlapping speech is still a problem."),
    ("A", "lt", "lt+m3", 140, 40, "Gerai, tada kitą savaitę surinksime daugiau pokalbių įrašų."),
    ("B", "en", "en-us+f3", 155, 70, "Sounds good. I will prepare the evaluation script."),
]
PAUSE_S = 0.8


def main(out_wav: Path) -> None:
    frames, labels, t, rate = [], [], 0.0, None
    with tempfile.TemporaryDirectory() as tmp:
        for i, (speaker, lang, voice, speed, pitch, text) in enumerate(LINES):
            part = Path(tmp) / f"{i}.wav"
            subprocess.run(
                ["espeak-ng", "-v", voice, "-s", str(speed), "-p", str(pitch), "-w", str(part), text], check=True
            )
            with wave.open(str(part), "rb") as f:
                rate = f.getframerate()
                data = f.readframes(f.getnframes())
            duration = len(data) / 2 / rate
            labels.append({"start": round(t, 2), "end": round(t + duration, 2), "speaker": speaker, "lang": lang, "text": text})
            frames += [data, b"\x00\x00" * int(PAUSE_S * rate)]
            t += duration + PAUSE_S
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(b"".join(frames))
    label_dir = Path(__file__).resolve().parent / "labels"
    label_dir.mkdir(exist_ok=True)
    (label_dir / "sintetinis.json").write_text(
        json.dumps({"segments": labels}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (label_dir / "sintetinis.txt").write_text("\n".join(line[-1] for line in LINES) + "\n", encoding="utf-8")
    print(f"{out_wav}: {t - PAUSE_S:.1f} s, labels in {label_dir}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "samples/sintetinis.wav"))
