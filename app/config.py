"""Environment + defaults. One frozen Options dataclass (§4.1, §6.3)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Options:
    asr_model: str = "small"
    asr_threads: int = 0  # 0 = cpu_count
    diar_model: str = "pyannote/speaker-diarization-3.1"
    lid_model: str = "speechbrain/lang-id-voxlingua107-ecapa"
    num_speakers: int | None = None
    min_speakers: int = 1
    max_speakers: int = 4
    max_duration_s: int = 3600
    min_utterance_gap_s: float = 0.8
    lid_min_window_s: float = 2.0
    lid_whisper_check: bool = True  # ask Whisper when VoxLingua is unsure (§4.5)
    redecode: bool = True  # decode again segments tagged in the other language
    hf_token: str | None = None
    data_dir: Path = Path("data")
    model_dir: Path = Path("models")
    language: str | None = None  # None = let Whisper guess; "lt"/"en" for a known-language file


_ENV = {
    "APP_ASR_MODEL": ("asr_model", str),
    "APP_MAX_DURATION_S": ("max_duration_s", int),
    "APP_DATA_DIR": ("data_dir", Path),
    "APP_LANGUAGE": ("language", str),
    "HF_TOKEN": ("hf_token", str),
}


def load_dotenv(path: str | Path = ".env") -> None:
    """KEY=VALUE lines from .env, without overriding the real environment."""
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def load_options(**overrides) -> Options:
    load_dotenv()
    values: dict = {}
    for env_name, (field, cast) in _ENV.items():
        raw = os.getenv(env_name)
        if raw:
            values[field] = cast(raw)
    values.update({k: v for k, v in overrides.items() if v is not None})
    return Options(**values)
