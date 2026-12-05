"""Speaker assignment and coalescing (§4.6). The only novel merge logic."""

from __future__ import annotations

from dataclasses import replace

from .asr import Seg
from .diarize import Turn


def _overlap(seg: Seg, turn: Turn) -> float:
    return min(seg.end, turn.end) - max(seg.start, turn.start)


def _gap(seg: Seg, turn: Turn) -> float:
    if turn.end < seg.start:
        return seg.start - turn.end
    if turn.start > seg.end:
        return turn.start - seg.end
    return 0.0


def assign_speakers(segs: list[Seg], turns: list[Turn]) -> None:
    if not turns:
        for seg in segs:
            seg.speaker = "SPEAKER_00"
        return
    for seg in segs:
        best: Turn | None = None
        best_overlap = 0.0
        for turn in turns:
            overlap = _overlap(seg, turn)
            if overlap > best_overlap:
                best, best_overlap = turn, overlap
        if best is None:  # segment sits in a diarization gap
            best = min(turns, key=lambda turn: _gap(seg, turn))
        seg.speaker = best.speaker


def coalesce(segs: list[Seg], max_gap: float, max_block_s: float = 15.0) -> list[Seg]:
    """Join same-speaker, same-language neighbours across short pauses.

    The block cap matters: ASR emits back-to-back segments with a 0 s gap, so without it a
    one-speaker file merges into a single cue and the timestamps stop meaning anything.
    """
    out: list[Seg] = []
    for seg in segs:
        previous = out[-1] if out else None
        if (
            previous
            and previous.speaker == seg.speaker
            and previous.lang == seg.lang
            and seg.start - previous.end <= max_gap
            and seg.end - previous.start <= max_block_s
        ):
            previous.end = seg.end
            previous.text = f"{previous.text} {seg.text}".strip()
        else:
            out.append(replace(seg))
    return out
