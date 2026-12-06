"""faster-whisper wrapper (§4.3).

`transcribe` returns the file-level detected language too — it is the fallback
for `und` segments in §4.5 step 3.
"""

from __future__ import annotations

import os
import sys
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
    lang_src: str = ""  # where `lang` came from: voxlingua, voxlingua_pair, whisper, smoothed, speaker, file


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


_MODELS: dict = {}


def get_model(opt: Options):
    """One WhisperModel per (size, threads), reused by LID's second opinion, re-decoding and the web worker."""
    from faster_whisper import WhisperModel  # lazy: heavyweight

    key = (opt.asr_model, opt.asr_threads)
    if key not in _MODELS:
        _MODELS[key] = WhisperModel(
            opt.asr_model,
            device="cpu",
            compute_type="int8",
            cpu_threads=opt.asr_threads or os.cpu_count() or 1,
        )
    return _MODELS[key]


def transcribe(
    wav: Path, opt: Options, on_progress: Callable[[float], None] | None = None
) -> tuple[list[Seg], str]:
    """`on_progress(0..1)` fires as segments are decoded, so a slow file is visibly slow, not stuck."""
    try:
        import faster_whisper  # noqa: F401  # lazy: heavyweight
    except ImportError as exc:
        raise AppError(
            "INTERNAL",
            f"faster-whisper could not be imported ({type(exc).__name__}: {exc}) — "
            f"check it is installed for this Python: {sys.executable}",
        ) from exc

    try:
        audio = _read_16k(wav)
        model = get_model(opt)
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


def lt_en_probs(audio, opt: Options) -> tuple[float, float] | None:
    """Whisper's own P(lt), P(en) for one stretch of audio — LID's second opinion (§4.5).

    Returns None when this faster-whisper has no `detect_language` (< 1.1) or the
    model cannot load; the caller then keeps `und`.
    """
    try:
        model = get_model(opt)
    except Exception:
        return None
    if not hasattr(model, "detect_language"):
        return None
    _lang, _prob, all_probs = model.detect_language(audio)
    probs = dict(all_probs)
    return float(probs.get("lt", 0.0)), float(probs.get("en", 0.0))


DIRECT_SOURCES = {"voxlingua", "voxlingua_pair", "whisper"}


def redecode(wav: Path, segs: list[Seg], opt: Options, decoded_as: str) -> int:
    """Decode again every segment whose language tag disagrees with the language it was decoded in.

    Whisper decodes the whole file in one language (forced or guessed from the first
    30 s), so in a code-switched conversation the other language comes out as a
    phonetic transliteration. Once LID has tagged a segment, decoding just that
    segment in its own language fixes the text. Returns how many segments changed.
    """
    # Only tags backed by audio evidence: a tag borrowed from a neighbour (speaker /
    # file fallback) is a guess, and decoding in the wrong language garbles good text.
    targets = [
        seg
        for seg in segs
        if seg.lang in {"lt", "en"} and seg.lang != decoded_as and seg.lang_src in DIRECT_SOURCES
    ]
    if not targets:
        return 0
    audio = _read_16k(wav)
    model = get_model(opt)
    changed = 0
    for seg in targets:
        chunk = audio[int(seg.start * 16000) : int(seg.end * 16000)]
        if len(chunk) < 16000 * 0.3:
            continue
        pieces, _info = model.transcribe(
            chunk,
            language=seg.lang,
            beam_size=5,
            vad_filter=False,  # the slice is already speech
            condition_on_previous_text=False,
            word_timestamps=False,
        )
        text = " ".join(piece.text.strip() for piece in pieces if piece.text and piece.text.strip())
        if text and text != seg.text:
            seg.text = text
            changed += 1
    return changed
