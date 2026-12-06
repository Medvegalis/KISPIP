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


PAIR_GATE = 0.8  # lt vs en share needed when VoxLingua's top label is a third language
PAIR_MIN_MASS = 0.05  # ...and P(lt) + P(en) must be at least this, or the pair is noise
WHISPER_GATE = 0.7  # Whisper's lt vs en share needed for the second opinion
WHISPER_MIN_MASS = 0.2


def tag_languages(wav: Path, segs: list[Seg], opt: Options) -> dict:
    """Tag each ASR segment lt / en / und. Returns how many tags came from each source.

    1. VoxLingua107 top label is lt/en with p >= 0.5 → take it.
    2. Otherwise compare only lt vs en: the system supports two languages, so a
       top label like "pl" or "la" on Lithuanian speech still carries signal in
       P(lt) / (P(lt) + P(en)). Take it when that share >= PAIR_GATE.
    3. Otherwise ask Whisper for P(lt), P(en) on the same window.
    4. Otherwise leave `und` for resolve_und.
    """
    stats = {"voxlingua": 0, "voxlingua_pair": 0, "whisper": 0, "und": 0}
    if not segs:
        return stats
    classifier = _load_classifier(opt)
    pcm = _read_pcm(wav)
    pair_index = _pair_index(classifier)

    for i, seg in enumerate(segs):
        start, end = _window(segs, i, opt.lid_min_window_s)
        if end - start < MIN_WINDOW_S:
            stats["und"] += 1
            continue
        chunk = pcm[int(start * RATE) * 2 : int(end * RATE) * 2]
        if len(chunk) < MIN_WINDOW_S * RATE * 2:
            stats["und"] += 1
            continue
        label, score, probs = _classify_full(classifier, chunk)
        if label in {"lt", "en"} and score >= 0.5:
            seg.lang, seg.lang_src = label, "voxlingua"
            stats["voxlingua"] += 1
            continue
        if pair_index and probs is not None:
            pair = pick_pair(
                float(probs[pair_index["lt"]]), float(probs[pair_index["en"]]), PAIR_GATE, PAIR_MIN_MASS
            )
            if pair:
                seg.lang, seg.lang_src = pair, "voxlingua_pair"
                stats["voxlingua_pair"] += 1
                continue
        if opt.lid_whisper_check:
            whisper = _whisper_opinion(chunk, opt)
            if whisper:
                seg.lang, seg.lang_src = whisper, "whisper"
                stats["whisper"] += 1
                continue
        stats["und"] += 1

    smooth(segs)
    return stats


def pick_pair(p_lt: float, p_en: float, gate: float, min_mass: float = 0.0) -> str | None:
    """lt or en when one holds >= `gate` of their combined probability, else None.

    `min_mass`: when neither language is plausible at all (P(lt) + P(en) tiny),
    the ratio between two near-zero numbers is noise — synthetic Lithuanian scored
    P(lt) = 0.0000, P(en) = 0.005 and would have become "en".
    """
    total = p_lt + p_en
    if total <= 0 or total < min_mass:
        return None
    if p_lt / total >= gate:
        return "lt"
    if p_en / total >= gate:
        return "en"
    return None


def smooth(segs: list[Seg]) -> None:
    """A short island between two equal labels is a LID error, not a language switch.

    Only within one speaker: a short "yes" from someone else between two Lithuanian
    turns may really be English.
    """
    for prev, cur, nxt in zip(segs, segs[1:], segs[2:]):
        if prev.speaker != cur.speaker or nxt.speaker != cur.speaker:
            continue
        if prev.lang == nxt.lang and cur.lang != prev.lang and cur.end - cur.start < 2.0:
            cur.lang, cur.lang_src = prev.lang, "smoothed"


def resolve_und(segs: list[Seg], fallback: str = "und", by_speaker: bool = True) -> None:
    """und → nearest resolved label of the SAME speaker, else the file-level language.

    Taking the previous label regardless of speaker carried English into the
    Lithuanian speaker's turns right after an English one (prototype test, Dec 2026).
    `by_speaker=False` (diarization skipped, so every segment is "SPEAKER_00"):
    neighbours say nothing about who is talking, so use the file language only.
    """
    if not by_speaker:
        for seg in segs:
            if seg.lang == "und" and fallback in {"lt", "en"}:
                seg.lang, seg.lang_src = fallback, "file"
        return
    resolved = [(seg.start, seg.end, seg.speaker, seg.lang) for seg in segs if seg.lang != "und"]
    for seg in segs:
        if seg.lang != "und":
            continue
        best, best_gap = None, None
        for start, end, speaker, lang in resolved:
            if speaker != seg.speaker:
                continue
            gap = max(start - seg.end, seg.start - end, 0.0)
            if best_gap is None or gap < best_gap:
                best, best_gap = lang, gap
        seg.lang = best or (fallback if fallback in {"lt", "en"} else "und")
        seg.lang_src = "speaker" if best else "file"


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
    kwargs = {}
    try:
        # SpeechBrain links savedir → HF cache with symlinks by default; on Windows that
        # needs admin or Developer Mode (WinError 1314). Copying the ~80 MB is fine.
        from speechbrain.utils.fetching import LocalStrategy

        kwargs["local_strategy"] = LocalStrategy.COPY
    except ImportError:  # speechbrain < 1.0 has no strategies
        pass
    return EncoderClassifier.from_hparams(
        source=opt.lid_model, savedir=str(savedir), run_opts={"device": "cpu"}, **kwargs
    )


def _classify(classifier, chunk: bytes) -> tuple[str, float]:
    label, confidence, _probs = _classify_full(classifier, chunk)
    return label, confidence


def _classify_full(classifier, chunk: bytes):
    """Top label, its probability, and the full probability vector (None if unavailable)."""
    import numpy as np
    import torch

    audio = torch.from_numpy(np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0).unsqueeze(0)
    log_probs, _score, _index, text = classifier.classify_batch(audio)
    raw = str(text[0] if len(text) else "und")
    # label format drifts between releases: "lt: Lithuanian", "[lt]", "lt"
    label = raw.strip("[]").split(":")[0].strip().lower()
    # the classifier ends in Softmax(apply_log=True), so `score` is a log-posterior
    # (always <= 0): convert to a probability before gating on it
    probs = log_probs.exp().reshape(-1)
    confidence = float(probs.max())
    return label, confidence, probs


def _pair_index(classifier) -> dict | None:
    """Positions of lt and en in VoxLingua's 107 outputs ("lt: Lithuanian" → 56)."""
    try:
        lab2ind = classifier.hparams.label_encoder.lab2ind
    except AttributeError:
        return None
    index = {}
    for name, pos in lab2ind.items():
        code = str(name).split(":")[0].strip().lower()
        if code in {"lt", "en"}:
            index[code] = int(pos)
    return index if len(index) == 2 else None


def _whisper_opinion(chunk: bytes, opt: Options) -> str | None:
    import numpy as np

    from .asr import lt_en_probs

    audio = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0
    try:
        probs = lt_en_probs(audio, opt)
    except Exception:  # a second opinion must never fail the job
        return None
    if not probs:
        return None
    return pick_pair(probs[0], probs[1], WHISPER_GATE, WHISPER_MIN_MASS)
