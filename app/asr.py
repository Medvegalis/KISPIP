"""faster-whisper wrapper (§4.3).

`transcribe` returns the file-level detected language too — it is the fallback
for `und` segments in §4.5 step 3.
"""

from __future__ import annotations

import os
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .config import Options
from .errors import AppError


@dataclass
class Seg:
    start: float
    end: float
    text: str
    speaker: str = "SPEAKER_00"
    lang: str = "und"


def _read_16k(wav: Path):
    """16 kHz mono PCM as float32 in [-1, 1] — the format CTranslate2 wants.

    Passing a path instead makes faster-whisper decode our own wav again through
    its own PyAV call, which breaks on newer PyAV (`metadata_errors` gone) and
    costs a second decode for nothing.
    """
    import numpy as np

    with wave.open(str(wav), "rb") as f:
        data = f.readframes(f.getnframes())
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def transcribe(
    wav: Path, opt: Options, on_progress: Callable[[float], None] | None = None
) -> tuple[list[Seg], str]:
    """`on_progress(0..1)` fires as segments are decoded, so a slow file is visibly slow, not stuck."""
    try:
        from faster_whisper import WhisperModel  # lazy: heavyweight
    except ImportError as exc:
        raise AppError("INTERNAL", "faster-whisper not installed — run pip install -r requirements.txt") from exc

    try:
        audio = _read_16k(wav)
        model = WhisperModel(
            opt.asr_model,
            device="cpu",
            compute_type="int8",
            cpu_threads=opt.asr_threads or os.cpu_count() or 1,
        )
        segments, info = model.transcribe(
            audio,
            language=opt.language,  # None = detect once from the first 30 s; "lt"/"en" to force
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=False,  # stops hallucination loops across switches
            word_timestamps=False,  # §5.4: not worth 30-50 % ASR time
        )
        segs = []
        duration = float(getattr(info, "duration", 0) or 0)
        for segment in segments:
            if segment.text and segment.text.strip():
                segs.append(Seg(float(segment.start), float(segment.end), segment.text.strip()))
            if on_progress and duration:
                on_progress(min(1.0, float(segment.end) / duration))
    except AppError:
        raise
    except Exception as exc:
        text = str(exc).lower()
        if "401" in text or "403" in text or "gated" in text or "token" in text:
            raise AppError("GATED_MODEL", "Could not download the ASR model — check network/HF access") from exc
        raise

    lang = (getattr(info, "language", None) or "und").lower()
    return segs, lang
