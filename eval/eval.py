"""Score a result.json against hand labels (§10).

    python -m eval.eval data/demo/result.json eval/labels/demo.json

Labels: eval/labels/<name>.json
    {"segments": [{"start": 0, "end": 4.3, "speaker": "A", "lang": "lt", "text": "..."}],
     "wer_span": [0, 180]}                      # optional: the stretch the .txt covers
plus eval/labels/<name>.txt — the hand-typed reference text for WER.
`text` per segment is optional; when present, WER is also split by language
(one alignment over the whole conversation, errors charged to each reference word's language).

Metrics:
  WER                  word error rate, lowercase, punctuation stripped, diacritics kept
  speaker attribution  share of labelled speech time given to the right speaker, after
                       mapping label speakers to result speakers by the best permutation
  LID accuracy         share of labelled lt/en segments whose predicted language
                       (time-weighted majority over the segment) is right
  code-switch recall   among labelled segments in a different language from the one
                       before, the share where the predicted language switched too
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from pathlib import Path


def normalise(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^\w\s']", " ", text)  # \w keeps ą č ę ė į š ų ū ž
    return text.split()


def _align(ref: list[str], hyp: list[str]) -> list[tuple[str, int | None]]:
    """Levenshtein alignment as (op, ref_index): ok / sub / del carry a ref index, ins carries the
    index of the reference word it follows (or None at the start)."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops = []
    i, j = n, m
    # On ties an insertion is taken before a substitution, so a split word ("pui ku" for
    # "puiku") is charged to that word and not to the one before it.
    while i or j:
        if i and j and ref[i - 1] == hyp[j - 1] and d[i][j] == d[i - 1][j - 1]:
            ops.append(("ok", i - 1))
            i, j = i - 1, j - 1
        elif j and d[i][j] == d[i][j - 1] + 1:
            ops.append(("ins", i - 1 if i else None))
            j -= 1
        elif i and j and d[i][j] == d[i - 1][j - 1] + 1:
            ops.append(("sub", i - 1))
            i, j = i - 1, j - 1
        else:
            ops.append(("del", i - 1))
            i -= 1
    return ops[::-1]


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate: (substitutions + deletions + insertions) / reference words."""
    ref, hyp = normalise(reference), normalise(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return sum(op != "ok" for op, _ in _align(ref, hyp)) / len(ref)


def wer_by_language(labels: list[dict], hypothesis: str) -> dict[str, float]:
    """WER split by the language of each reference word.

    One alignment over the whole conversation, then every error is charged to the
    language of the reference word it touches — so it stays correct even when the
    system merged a Lithuanian and an English turn into one segment.
    """
    ref, ref_lang = [], []
    for lab in sorted(labels, key=lambda s: s["start"]):
        if not lab.get("text"):
            continue
        words = normalise(lab["text"])
        ref += words
        ref_lang += [lab.get("lang", "und")] * len(words)
    if not ref:
        return {}
    errors: dict[str, int] = {}
    for op, idx in _align(ref, normalise(hypothesis)):
        if op == "ok":
            continue
        lang = ref_lang[idx] if idx is not None else ref_lang[0]
        errors[lang] = errors.get(lang, 0) + 1
    totals: dict[str, int] = {}
    for lang in ref_lang:
        totals[lang] = totals.get(lang, 0) + 1
    return {lang: errors.get(lang, 0) / total for lang, total in totals.items() if lang in {"lt", "en"}}


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _majority(label: dict, predicted: list[dict], key: str) -> str | None:
    """Time-weighted majority of `key` among predicted segments overlapping a labelled one."""
    weight: dict[str, float] = {}
    for seg in predicted:
        o = _overlap(label["start"], label["end"], seg["start"], seg["end"])
        if o > 0:
            weight[seg[key]] = weight.get(seg[key], 0.0) + o
    return max(weight, key=weight.get) if weight else None


def speaker_attribution(labels: list[dict], predicted: list[dict]) -> tuple[float, dict]:
    ref_speakers = sorted({seg["speaker"] for seg in labels})
    hyp_speakers = sorted({seg["speaker"] for seg in predicted})
    # overlap[r][h]: seconds where label speaker r and predicted speaker h coincide
    overlap = {r: {h: 0.0 for h in hyp_speakers} for r in ref_speakers}
    for lab in labels:
        for seg in predicted:
            overlap[lab["speaker"]][seg["speaker"]] += _overlap(lab["start"], lab["end"], seg["start"], seg["end"])
    total = sum(lab["end"] - lab["start"] for lab in labels)
    if not total:
        return 0.0, {}
    padded = hyp_speakers + [None] * max(0, len(ref_speakers) - len(hyp_speakers))
    best, best_map = -1.0, {}
    for perm in itertools.permutations(padded, len(ref_speakers)):  # 4! = 24 at most
        mapping = dict(zip(ref_speakers, perm))
        correct = sum(overlap[r][h] for r, h in mapping.items() if h is not None)
        if correct > best:
            best, best_map = correct, mapping
    return best / total, best_map


def lid_accuracy(labels: list[dict], predicted: list[dict]) -> tuple[float, int]:
    scored = [lab for lab in labels if lab.get("lang") in {"lt", "en"}]
    if not scored:
        return 0.0, 0
    right = sum(1 for lab in scored if _majority(lab, predicted, "lang") == lab["lang"])
    return right / len(scored), len(scored)


def code_switch_recall(labels: list[dict], predicted: list[dict]) -> tuple[float, int]:
    """Among labelled segments whose language differs from the previous labelled segment
    (whoever spoke it), the share where the predicted language changed to the right one too."""
    switches, before = [], None
    for lab in sorted(labels, key=lambda s: s["start"]):
        if lab.get("lang") not in {"lt", "en"}:
            continue
        if before and lab["lang"] != before:
            switches.append(lab)
        before = lab["lang"]
    if not switches:
        return float("nan"), 0
    hit = sum(1 for lab in switches if _majority(lab, predicted, "lang") == lab["lang"])
    return hit / len(switches), len(switches)


def _text_in(predicted: list[dict], start: float, end: float) -> str:
    return " ".join(seg["text"] for seg in predicted if start <= (seg["start"] + seg["end"]) / 2 <= end)


def evaluate(result: dict, labels: dict, reference_text: str | None) -> dict:
    predicted = result["segments"]
    lab_segs = labels["segments"]
    report: dict = {}
    if reference_text is not None:
        span = labels.get("wer_span") or [0.0, float("inf")]
        report["wer"] = wer(reference_text, _text_in(predicted, *span))
    all_text = " ".join(seg["text"] for seg in sorted(predicted, key=lambda s: s["start"]))
    for lang, value in wer_by_language(lab_segs, all_text).items():
        report[f"wer_{lang}"] = value
    report["speaker_attribution"], report["speaker_map"] = speaker_attribution(lab_segs, predicted)
    report["lid_accuracy"], report["lid_n"] = lid_accuracy(lab_segs, predicted)
    report["code_switch_recall"], report["code_switch_n"] = code_switch_recall(lab_segs, predicted)
    return report


def _table(report: dict) -> str:
    def pct(x):
        return "n/a" if x != x else f"{100 * x:.1f} %"  # x != x: NaN

    rows = []
    if "wer" in report:
        rows.append(("WER", pct(report["wer"])))
    for lang in ("lt", "en"):
        if f"wer_{lang}" in report:
            rows.append((f"WER ({lang})", pct(report[f"wer_{lang}"])))
    mapping = ", ".join(f"{k}→{v}" for k, v in report["speaker_map"].items())
    rows.append(("Speaker attribution", f"{pct(report['speaker_attribution'])}  ({mapping})"))
    rows.append(("LID accuracy", f"{pct(report['lid_accuracy'])}  (n={report['lid_n']})"))
    rows.append(("Code-switch recall", f"{pct(report['code_switch_recall'])}  (n={report['code_switch_n']})"))
    width = max(len(name) for name, _ in rows)
    return "\n".join(f"{name.ljust(width)}  {value}" for name, value in rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Score a result.json against hand labels")
    p.add_argument("result", type=Path, help="result.json produced by app.cli / the web UI")
    p.add_argument("labels", type=Path, help="eval/labels/<name>.json; <name>.txt next to it is used for WER")
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    args = p.parse_args(argv)

    result = json.loads(args.result.read_text(encoding="utf-8"))
    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    txt = args.labels.with_suffix(".txt")
    reference_text = txt.read_text(encoding="utf-8") if txt.is_file() else None
    report = evaluate(result, labels, reference_text)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2) if args.json else _table(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
