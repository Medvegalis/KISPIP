"""CLI front-end (§6.1). Exit codes: 0 ok, 2 bad input, 3 model/auth, 4 no speech, 5 internal."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

from .config import load_options
from .errors import AppError, to_app_error
from .pipeline import run


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m app.cli",
        description="Transcribe one audio file to JSON + SRT + MD (LT/EN, offline after first run).",
    )
    p.add_argument("input", type=Path, help="wav, mp3, m4a, ogg or flac")
    p.add_argument("-o", "--out", type=Path, default=None, help="output directory (default: APP_DATA_DIR)")
    p.add_argument("--speakers", type=int, default=None, help="exact number of speakers, overrides auto-detect")
    p.add_argument("--model", default=None, help="tiny|base|small|medium (default: small)")
    p.add_argument(
        "--language",
        choices=("auto", "lt", "en"),
        default=None,
        help="force the spoken language; auto-detect is unreliable on short or noisy files",
    )
    p.add_argument(
        "--no-redecode",
        action="store_true",
        help="skip decoding segments again in their tagged language (faster, worse on mixed lt/en)",
    )
    p.add_argument("--json-only", action="store_true", help="write result.json only")
    p.add_argument("--keep-wav", action="store_true", help="keep the normalised input.wav in the output dir")
    p.add_argument("--quiet", action="store_true", help="only errors")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # diacritics on a cp1252 console
    opt = load_options(asr_model=args.model, num_speakers=args.speakers, language=args.language)
    if args.language == "auto":  # explicit --language auto beats APP_LANGUAGE in .env
        opt = replace(opt, language=None)
    if args.no_redecode:
        opt = replace(opt, redecode=False)
    out_dir = args.out or opt.data_dir

    if not args.input.is_file():
        print(f"error: no such file: {args.input}", file=sys.stderr)
        return 2

    started = time.perf_counter()
    shown = -10  # last printed pct, so ASR progress is ~10 lines not 200

    def on_stage(name: str, pct: int) -> None:
        nonlocal shown
        if args.quiet or (pct < shown + 5 and pct < 100):
            return
        shown = pct
        print(f"[{pct:3d}%] {name} {time.perf_counter() - started:5.0f}s", file=sys.stderr, flush=True)

    try:
        result = run(
            args.input,
            out_dir,
            opt,
            on_stage=on_stage,
            keep_wav=args.keep_wav,
            json_only=args.json_only,
        )
    except AppError as exc:
        print(f"error: {exc.message}", file=sys.stderr)
        return exc.exit_code
    except Exception as exc:
        error = to_app_error(exc)
        print(f"error: {error.message}", file=sys.stderr)
        return error.exit_code

    if not args.quiet:
        timings = ", ".join(f"{k} {v}s" for k, v in result["timings_s"].items())
        speakers = ", ".join(s["label"] for s in result["speakers"]) or "none"
        print(f"done: {len(result['segments'])} segments, speakers: {speakers}", file=sys.stderr)
        print(f"timings: {timings}", file=sys.stderr)
        for warning in result["warnings"]:
            print(f"warning: {warning}", file=sys.stderr)
        print(f"output: {Path(out_dir).resolve()}", file=sys.stderr)

    return 4 if not result["segments"] else 0


if __name__ == "__main__":
    sys.exit(main())
