"""Result writers: JSON (frozen schema §5.1), SRT, Markdown (§4.7)."""

from __future__ import annotations

import json
from pathlib import Path


def stamp(seconds: float) -> str:
    """HH:MM:SS,mmm — truncation, never rounding, so a cue never starts after it ends."""
    ms = int(max(seconds, 0.0) * 1000)
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    secs, ms = divmod(ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def write_all(result: dict, out_dir: Path, json_only: bool = False) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    json_path = out_dir / "result.json"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    paths["json"] = json_path
    if json_only:
        return paths

    paths["srt"] = _write_srt(result, out_dir / "out.srt")
    paths["md"] = _write_md(result, out_dir / "out.md")
    return paths


def _labels(result: dict) -> dict[str, str]:
    return {s["id"]: s.get("label") or s["id"] for s in result["speakers"]}


def _write_srt(result: dict, path: Path) -> Path:
    names = _labels(result)
    blocks = []
    for i, seg in enumerate(result["segments"], 1):
        start = seg["start"]
        end = max(seg["end"], start + 0.01)
        text = " ".join(seg["text"].split())  # newlines inside a cue break parsers
        blocks.append(f"{i}\n{stamp(start)} --> {stamp(end)}\n{names.get(seg['speaker'], seg['speaker'])}: {text}")
    path.write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")
    return path


def _write_md(result: dict, path: Path) -> Path:
    names = _labels(result)
    segments = result["segments"]
    total = sum(max(seg["end"] - seg["start"], 0.001) for seg in segments) or 1.0
    mix: dict[str, float] = {}
    for seg in segments:
        mix[seg["lang"]] = mix.get(seg["lang"], 0.0) + max(seg["end"] - seg["start"], 0.001)
    lang_line = ", ".join(
        f"{lang} {100 * value / total:.1f}%" for lang, value in sorted(mix.items(), key=lambda kv: -kv[1])
    )
    models = result["models"]

    lines = [
        f"# {result['file']}",
        "",
        f"- duration: {stamp(result['duration_s'])} ({result['duration_s']:.1f} s)",
        f"- models: asr {models['asr']}, diarize {models['diar']}, lid {models['lid']}",
        f"- speakers: {len(result['speakers'])} ({', '.join(names.values())})",
        f"- languages: {lang_line or 'und'}",
    ]
    if result["warnings"]:
        lines.append(f"- warnings: {'; '.join(result['warnings'])}")
    lines += ["", "---", ""]

    for seg in segments:
        clock = stamp(seg["start"])[3:8]
        name = names.get(seg["speaker"], seg["speaker"])
        lines += [f"**[{clock}] {name} ({seg['lang']}):** {' '.join(seg['text'].split())}", ""]

    path.write_text("\n".join(lines), encoding="utf-8")
    return path
