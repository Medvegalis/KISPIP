"""Language ID: VoxLingua107 windows, smoothing, `und` resolution (§4.5).

Runs on ASR segments, never on coalesced ones: `lang` is a merge key.
"""

from __future__ import annotations

import wave
from pathlib import Path

from .asr import Seg
from .config import Options
from .errors import AppError

RATE = 16000
MIN_WINDOW_S = 1.0  # §8: skip anything shorter, the model is noise there


def tag_languages(wav: Path, segs: list[Seg], opt: Options) -> None:
    if not segs:
        return
    classifier = _load_classifier(opt)
    pcm = _read_pcm(wav)

    for i, seg in enumerate(segs):
        start, end = _window(segs, i, opt.lid_min_window_s)
        if end - start < MIN_WINDOW_S:
            continue
        chunk = pcm[int(start * RATE) * 2 : int(end * RATE) * 2]
        if len(chunk) < MIN_WINDOW_S * RATE * 2:
            continue
        label, score = _classify(classifier, chunk)
        if label in {"lt", "en"} and score >= 0.5:
            seg.lang = label

    smooth(segs)


def smooth(segs: list[Seg]) -> None:
    """A short island between two equal labels is a LID error, not a language switch."""
    for prev, cur, nxt in zip(segs, segs[1:], segs[2:]):
        if prev.lang == nxt.lang and cur.lang != prev.lang and cur.end - cur.start < 2.0:
            cur.lang = prev.lang


def resolve_und(segs: list[Seg], fallback: str = "und") -> None:
    """und → previous resolved label, else the file-level detected language."""
    previous = "und"
    for seg in segs:
        if seg.lang == "und":
            seg.lang = previous if previous != "und" else (fallback if fallback in {"lt", "en"} else "und")
        previous = seg.lang


def _window(segs: list[Seg], i: int, min_window_s: float) -> tuple[float, float]:
    """Extend a short segment into same-speaker neighbours until it is long enough to classify."""
    seg = segs[i]
    start, end = seg.start, seg.end
    j = i
    while end - start < min_window_s and j + 1 < len(segs) and segs[j + 1].speaker == seg.speaker:
        j += 1
        end = segs[j].end
    k = i
    while end - start < min_window_s and k - 1 >= 0 and segs[k - 1].speaker == seg.speaker:
        k -= 1
        start = segs[k].start
    return start, end


def _read_pcm(wav: Path) -> bytes:
    with wave.open(str(wav), "rb") as f:
        return f.readframes(f.getnframes())


def _load_classifier(opt: Options):
    try:
        from speechbrain.inference.classifiers import EncoderClassifier
    except ImportError:
        try:
            from speechbrain.pretrained import EncoderClassifier  # speechbrain <1.0
        except ImportError as exc:
            raise AppError(
                "LID_UNAVAILABLE",
                "speechbrain not installed — language tags fall back to the file language",
            ) from exc

    savedir = Path(opt.model_dir) / "lid"
    savedir.mkdir(parents=True, exist_ok=True)
    return EncoderClassifier.from_hparams(
        source=opt.lid_model, savedir=str(savedir), run_opts={"device": "cpu"}
    )


def _classify(classifier, chunk: bytes) -> tuple[str, float]:
    import numpy as np
    import torch

    audio = torch.from_numpy(np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0).unsqueeze(0)
    log_probs, _score, _index, text = classifier.classify_batch(audio)
    raw = str(text[0] if len(text) else "und")
    # label format drifts between releases: "lt: Lithuanian", "[lt]", "lt"
    label = raw.strip("[]").split(":")[0].strip().lower()
    # the classifier ends in Softmax(apply_log=True), so `score` is a log-posterior
    # (always <= 0): convert to a probability before gating on it
    confidence = float(log_probs.exp().max())
    # shortcut: fixed 0.5 confidence gate, upgrade if LID accuracy <70 % (§13)
    return label, confidence
