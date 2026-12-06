"""Web jobs: one directory per job, atomic meta.json, one worker thread (§3.3, §5.2, §5.3).

Job state lives on disk only. The UI polls meta.json; nothing in memory has to
survive a restart, and a job that was running when the server stopped is marked
as interrupted on the next start.
"""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import threading
import time
import uuid
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Callable

from . import writers
from .config import Options
from .errors import AppError, to_app_error

JOB_ID = re.compile(r"^[0-9a-z]{32}$")
AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm", ".mp4", ".aac", ".opus"}
MAX_SPEAKER_NAME = 40
SWEEP_AFTER_S = 7 * 24 * 3600

# HTTP status per error code (§7) — the web layer reports it, the job keeps the code.
HTTP_STATUS = {
    "NO_TOKEN": 400,
    "GATED_MODEL": 400,
    "BAD_CODEC": 415,
    "NO_AUDIO": 422,
    "TOO_LONG": 413,
    "OOM": 500,
    "INTERNAL": 500,
}


class JobStore:
    def __init__(self, data_dir: Path) -> None:
        self.root = (Path(data_dir) / "jobs").resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    # ---- paths -------------------------------------------------------------
    def path(self, job_id: str) -> Path | None:
        """The job directory, or None for anything that is not a well-formed, existing job id."""
        if not isinstance(job_id, str) or not JOB_ID.match(job_id):
            return None
        path = (self.root / job_id).resolve()
        if not path.is_relative_to(self.root) or not path.is_dir():
            return None
        return path

    # ---- lifecycle ---------------------------------------------------------
    def create(self, original_name: str, suffix: str, options: dict) -> tuple[str, Path]:
        job_id = uuid.uuid4().hex
        job_dir = self.root / job_id
        job_dir.mkdir()
        self.write_meta(
            job_id,
            {
                "id": job_id,
                "status": "uploading",
                "stage": "uploading",
                "pct": 0,
                "created": datetime.now().astimezone().isoformat(timespec="seconds"),
                "file": original_name[:200],
                "options": options,
                "error": None,
                "warnings": [],
            },
        )
        return job_id, job_dir / f"upload{suffix}"

    def read_meta(self, job_id: str) -> dict | None:
        path = self.path(job_id)
        if path is None:
            return None
        try:
            return json.loads((path / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def write_meta(self, job_id: str, meta: dict) -> None:
        """Atomic: the poller never sees a half-written file."""
        job_dir = self.root / job_id
        tmp = job_dir / "meta.json.tmp"
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, job_dir / "meta.json")

    def update_meta(self, job_id: str, **changes) -> dict:
        meta = self.read_meta(job_id) or {"id": job_id}
        meta.update(changes)
        self.write_meta(job_id, meta)
        return meta

    def read_result(self, job_id: str) -> dict | None:
        path = self.path(job_id)
        if path is None or not (path / "result.json").is_file():
            return None
        return json.loads((path / "result.json").read_text(encoding="utf-8"))

    def delete(self, job_id: str) -> bool:
        path = self.path(job_id)
        if path is None:
            return False
        shutil.rmtree(path, ignore_errors=True)
        return True

    def rename_speakers(self, job_id: str, names: dict) -> dict:
        """{"SPEAKER_00": "Medas"} → new labels in result.json, out.srt and out.md."""
        result = self.read_result(job_id)
        if result is None:
            raise KeyError(job_id)
        known = {speaker["id"] for speaker in result["speakers"]}
        for speaker_id, name in names.items():
            if speaker_id not in known:
                raise ValueError(f"unknown speaker: {speaker_id}")
            if not isinstance(name, str) or not name.strip():
                raise ValueError("speaker names must be non-empty text")
        for speaker in result["speakers"]:
            if speaker["id"] in names:
                speaker["label"] = " ".join(names[speaker["id"]].split())[:MAX_SPEAKER_NAME]
        job_dir = self.path(job_id)
        writers.write_all(result, job_dir, json_only=not (job_dir / "out.srt").exists())
        return result

    def recover_and_sweep(self) -> None:
        """On start: jobs left mid-flight by a stopped server become errors; week-old jobs are removed."""
        now = time.time()
        for job_dir in self.root.iterdir():
            if not job_dir.is_dir() or not JOB_ID.match(job_dir.name):
                continue
            if now - job_dir.stat().st_mtime > SWEEP_AFTER_S:
                shutil.rmtree(job_dir, ignore_errors=True)
                continue
            meta = self.read_meta(job_dir.name)
            if meta and meta.get("status") in {"uploading", "queued", "running"}:
                self.update_meta(
                    job_dir.name,
                    status="error",
                    error={"code": "INTERRUPTED", "message": "The server stopped before this job finished — upload again"},
                )
                for upload in job_dir.glob("upload.*"):
                    upload.unlink(missing_ok=True)


class Worker:
    """queue.Queue + ONE thread: Whisper already uses every core, a second job would thrash (§3.3)."""

    def __init__(self, store: JobStore, opt: Options, run: Callable | None = None) -> None:
        self.store = store
        self.opt = opt
        self._run = run  # injectable for tests; defaults to pipeline.run
        self.queue: queue.Queue[str | None] = queue.Queue()
        self.thread = threading.Thread(target=self._loop, name="job-worker", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.queue.put(None)

    def submit(self, job_id: str) -> None:
        self.store.update_meta(job_id, status="queued", stage="queued", pct=0)
        self.queue.put(job_id)

    def _loop(self) -> None:
        while True:
            job_id = self.queue.get()
            if job_id is None:
                return
            try:
                self.process(job_id)
            finally:
                self.queue.task_done()

    def process(self, job_id: str) -> None:
        job_dir = self.store.path(job_id)
        if job_dir is None:  # deleted while queued
            return
        meta = self.store.read_meta(job_id) or {}
        uploads = list(job_dir.glob("upload.*"))
        if not uploads:
            self.store.update_meta(job_id, status="error", error={"code": "NO_AUDIO", "message": "Upload is missing"})
            return
        options = meta.get("options") or {}
        opt = replace(
            self.opt,
            language=options.get("language") or None,
            num_speakers=options.get("speakers") or None,
        )
        run = self._run
        if run is None:
            from .pipeline import run  # lazy: pulls the model wrappers

        def on_stage(name: str, pct: int) -> None:
            if self.store.path(job_id) is not None:  # the user may delete a running job
                self.store.update_meta(job_id, status="running", stage=name, pct=pct)

        self.store.update_meta(job_id, status="running", stage="ingesting", pct=1)
        try:
            result = run(uploads[0], job_dir, opt, on_stage=on_stage)
            if self.store.path(job_id) is not None:
                self.store.update_meta(job_id, status="done", stage="done", pct=100, warnings=result.get("warnings", []))
        except Exception as exc:  # noqa: BLE001 — every failure becomes one code + one sentence
            err = exc if isinstance(exc, AppError) else to_app_error(exc)
            if self.store.path(job_id) is not None:
                self.store.update_meta(
                    job_id,
                    status="error",
                    error={"code": err.code, "message": err.message, "http": HTTP_STATUS.get(err.code, 500)},
                )
        finally:
            for upload in uploads:  # the original is not needed once input.wav/result exist
                upload.unlink(missing_ok=True)
