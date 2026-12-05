"""pyannote wrapper (§4.4). Returns [] only if the pipeline decides to skip it."""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

from .config import Options
from .errors import AppError

RATE = 16000


@dataclass
class Turn:
    start: float
    end: float
    speaker: str


def _waveform(wav: Path):
    """(1, samples) float32 in [-1, 1].

    Passing a path makes pyannote call `torchaudio.info`, which torchaudio 2.9+ no
    longer has — an in-memory waveform skips that decoder entirely (§4.4).
    """
    import numpy as np
    import torch

    with wave.open(str(wav), "rb") as f:
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    return torch.from_numpy(pcm).unsqueeze(0)


def _annotation(diar):
    # pyannote >=3.3 wraps the annotation; older versions return it directly
    return getattr(diar, "speaker_diarization", diar)


def _token_wrapper(download):
    """huggingface_hub 1.0 renamed `use_auth_token` to `token`; pyannote 3.x still sends the old one."""

    def wrapper(*args, **kwargs):
        if "use_auth_token" in kwargs:
            kwargs["token"] = kwargs.pop("use_auth_token")
        return download(*args, **kwargs)

    return wrapper


def _load_compat(load):
    """torch >= 2.6 defaults `weights_only=True`, which rejects pyannote's pickled checkpoints."""

    def wrapper(*args, **kwargs):
        if kwargs.get("weights_only") is None:  # also covers an explicit weights_only=None
            kwargs["weights_only"] = False
        return load(*args, **kwargs)

    return wrapper


def _weights_only_compat() -> None:
    """Patch `torch.load` in place, once per process.

    pyannote 3.x loads its checkpoints through lightning, which does not pass
    `weights_only`; the checkpoint is a full pickle (pipeline/segmentation
    objects), not a bare state dict, so the 2.6+ safe default cannot load it.
    Only trusted, gated HF checkpoints reach this path.
    """
    import torch

    if getattr(torch.load, "_load_compat", False):
        return
    torch.load = _load_compat(torch.load)
    torch.load._load_compat = True


def _hub_auth_compat() -> None:
    """Make pyannote 3.x downloadable on huggingface_hub >= 1.0, in place, once."""
    import inspect
    import sys

    import huggingface_hub

    if "use_auth_token" in inspect.signature(huggingface_hub.hf_hub_download).parameters:
        return  # old hub: nothing to translate
    original = huggingface_hub.hf_hub_download
    patched = _token_wrapper(original)
    huggingface_hub.hf_hub_download = patched
    for module in list(sys.modules.values()):
        if getattr(module, "hf_hub_download", None) is original:  # pyannote bound it at import
            module.hf_hub_download = patched


def _map_load_error(exc: Exception) -> AppError:
    name = type(exc).__name__
    text = str(exc).lower()
    if name == "GatedRepoError" or "403" in text or "gated" in text or "awaiting a review" in text:
        return AppError(
            "GATED_MODEL",
            "Accept the terms for pyannote/speaker-diarization-3.1 and pyannote/segmentation-3.0",
        )
    detail = f"{name}: {exc}".replace("\n", " ")[:220]
    return AppError("INTERNAL", f"Diarization could not load — {detail}")


def diarize(wav: Path, opt: Options) -> list[Turn]:
    if not opt.hf_token:
        raise AppError("NO_TOKEN", "HF_TOKEN missing — set it in .env to get speaker labels")

    try:
        import torch
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise AppError("NO_TOKEN", "pyannote/torch not installed — run pip install -r requirements.txt") from exc
    except Exception as exc:  # pyannote 3.1 imports torchaudio.AudioMetaData, gone since 2.9
        if "torchaudio" not in str(exc):
            raise
        raise AppError(
            "DEPS",
            "pyannote needs torchaudio<2.9 — pip install torch==2.8.0 torchaudio==2.8.0 "
            "--index-url https://download.pytorch.org/whl/cpu",
        ) from exc

    _hub_auth_compat()
    _weights_only_compat()
    try:
        try:
            pipe = Pipeline.from_pretrained(opt.diar_model, token=opt.hf_token)
        except TypeError:  # pyannote 3.x signature
            pipe = Pipeline.from_pretrained(opt.diar_model, use_auth_token=opt.hf_token)
    except Exception as exc:
        raise _map_load_error(exc) from exc

    pipe.to(torch.device("cpu"))
    file = {"waveform": _waveform(wav), "sample_rate": RATE}
    if opt.num_speakers:
        diar = pipe(file, num_speakers=opt.num_speakers)
    else:
        diar = pipe(file, min_speakers=opt.min_speakers, max_speakers=opt.max_speakers)

    turns = [
        Turn(float(turn.start), float(turn.end), str(label))
        for turn, _, label in _annotation(diar).itertracks(yield_label=True)
    ]
    turns.sort(key=lambda t: t.start)
    return turns
