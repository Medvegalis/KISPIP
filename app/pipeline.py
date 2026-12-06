"""Orchestration: ingest → asr → diarize → lid → merge → write (§3.1).

`on_stage(name, pct)` is the only callback; CLI prints it, a future web layer
would write it into meta.json.
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from . import merge, writers
from .asr import Seg, redecode, transcribe
from .config import Options
from .diarize import diarize
from .errors import AppError
from .ingest import to_wav16k
from .lid import resolve_und, tag_languages

# A stage that cannot run (no token / not installed) degrades the result, it does not fail the job.
DEGRADABLE = {
    "diarize": {"NO_TOKEN", "GATED_MODEL", "DEPS"},
    "lid": {"NO_TOKEN", "GATED_MODEL", "LID_UNAVAILABLE"},
}


def run(
    src: Path,
    out_dir: Path,
    opt: Options,
    on_stage: Callable[[str, int], None] | None = None,
    keep_wav: bool = False,
    json_only: bool = False,
) -> dict:
    src, out_dir = Path(src), Path(out_dir)
    notify = on_stage or (lambda name, pct: None)
    warnings: list[str] = []
    timings: dict[str, float] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    wav = out_dir / "input.wav"  # §5.2: one normalised format, deleted unless --keep-wav

    try:
        notify("ingesting", 2)
        started = time.perf_counter()
        duration = to_wav16k(src, wav, opt.max_duration_s)
        timings["ingest"] = round(time.perf_counter() - started, 2)

        notify("asr", 8)
        started = time.perf_counter()
        segs, detected_lang = transcribe(
            wav, opt, on_progress=lambda done: notify("asr", 8 + int(44 * done))
        )
        timings["asr"] = round(time.perf_counter() - started, 2)
        if not segs:
            warnings.append("no speech detected")
        elif not opt.language and detected_lang not in {"lt", "en"}:
            warnings.append(
                f"Whisper transcribed the file as '{detected_lang}' — if that is wrong, "
                "rerun with --language lt"
            )

        notify("diarize", 55)
        started = time.perf_counter()
        try:
            turns = diarize(wav, opt)
            if len({turn.speaker for turn in turns}) == 1:
                warnings.append("1 speaker detected")
        except AppError as exc:
            if exc.code not in DEGRADABLE["diarize"]:
                raise
            turns = []
            warnings.append(f"diarization skipped: {exc.message}")
        timings["diarize"] = round(time.perf_counter() - started, 2)

        # Speakers first: LID extends short segments only into same-speaker neighbours (§4.5).
        merge.assign_speakers(segs, turns)
        segs.sort(key=lambda seg: seg.start)

        notify("lid", 75)
        started = time.perf_counter()
        try:
            tag_languages(wav, segs, opt)
        except AppError as exc:
            if exc.code not in DEGRADABLE["lid"]:
                raise
            warnings.append(f"language ID skipped: {exc.message}")
        timings["lid"] = round(time.perf_counter() - started, 2)

        resolve_und(segs, detected_lang, by_speaker=bool(turns))

        # Whisper decoded the whole file in one language; segments LID tagged as the
        # other language come out transliterated, so decode those again in their own.
        decoded_as = opt.language or detected_lang
        if opt.redecode and segs:
            notify("redecode", 85)
            started = time.perf_counter()
            try:
                changed = redecode(wav, segs, opt, decoded_as)
                if changed:
                    noun = "segment" if changed == 1 else "segments"
                    warnings.append(f"re-decoded {changed} {noun} in their tagged language")
            except Exception as exc:  # better text is a bonus, never a failure
                warnings.append(f"re-decoding skipped: {exc}")
            timings["redecode"] = round(time.perf_counter() - started, 2)

        notify("merge", 92)
        started = time.perf_counter()
        segs = merge.coalesce(segs, opt.min_utterance_gap_s)
        timings["merge"] = round(time.perf_counter() - started, 2)

        low_confidence = sum(1 for seg in segs if seg.lang == "und")
        if low_confidence:
            warnings.append(f"language ID confidence low: {low_confidence} segments")

        result = {
            "schema": 1,
            "file": src.name,
            "duration_s": round(duration, 2),
            "created": datetime.now().astimezone().isoformat(timespec="seconds"),
            "models": {"asr": f"{opt.asr_model}/int8", "diar": opt.diar_model, "lid": "voxlingua107+whisper" if opt.lid_whisper_check else "voxlingua107"},
            "timings_s": timings,
            "speakers": _speakers(segs),
            "segments": [
                {
                    "start": round(seg.start, 3),
                    "end": round(seg.end, 3),
                    "speaker": seg.speaker,
                    "lang": seg.lang,
                    "text": seg.text,
                }
                for seg in segs
            ],
            "warnings": warnings,
        }

        notify("writing", 97)
        writers.write_all(result, out_dir, json_only=json_only)
        notify("done", 100)
        return result
    finally:
        if not keep_wav:
            wav.unlink(missing_ok=True)


def _speakers(segs: list[Seg]) -> list[dict]:
    speakers: list[dict] = []
    for speaker_id in dict.fromkeys(seg.speaker for seg in segs):
        langs = sorted({seg.lang for seg in segs if seg.speaker == speaker_id})
        speakers.append({"id": speaker_id, "label": f"Speaker {len(speakers) + 1}", "langs": langs})
    return speakers
