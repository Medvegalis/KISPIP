"""Decode any PyAV-readable audio to 16 kHz mono s16 wav (§4.2).

Every downstream stage reads exactly one format; no ffmpeg subprocess.
"""

from __future__ import annotations

import wave
from pathlib import Path

from .errors import AppError

RATE = 16000


def to_wav16k(src: Path, dst: Path, max_duration_s: int = 3600) -> float:
    """Returns duration in seconds."""
    try:
        import av  # lazy: stdlib-only tests must stay importable without the wheels
    except ImportError as exc:
        raise AppError("INTERNAL", "PyAV not installed — run pip install -r requirements.txt") from exc

    try:
        container = av.open(str(src))
    except Exception as exc:
        raise AppError("BAD_CODEC", "Unsupported file — try wav/m4a/mp3") from exc

    with container:
        if not container.streams.audio:
            raise AppError("NO_AUDIO", "No audio track found")
        audio = container.streams.audio[0]
        if audio.duration and audio.time_base:
            if float(audio.duration * audio.time_base) > max_duration_s:
                raise AppError("TOO_LONG", f"File longer than {max_duration_s // 60} min")

        resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
        samples = 0
        with wave.open(str(dst), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(RATE)
            try:
                for frame in container.decode(audio):
                    for chunk in resampler.resample(frame):
                        out.writeframes(chunk.to_ndarray().tobytes())
                        samples += chunk.samples
                        if samples > max_duration_s * RATE:
                            raise AppError("TOO_LONG", f"File longer than {max_duration_s // 60} min")
                for chunk in resampler.resample(None):  # flush the resampler tail
                    out.writeframes(chunk.to_ndarray().tobytes())
                    samples += chunk.samples
            except AppError:
                raise
            except Exception as exc:
                raise AppError("BAD_CODEC", "Unsupported file — try wav/m4a/mp3") from exc

    if not samples:
        raise AppError("NO_AUDIO", "No audio track found")
    return samples / RATE
