"""Local web UI: upload → progress → transcript → rename speakers → download (§6.2, FR-05).

    python -m app.web            # http://127.0.0.1:8000

Binds 127.0.0.1 only — that, plus job ids validated before any path join, is the
security model (§11). No list endpoint, no auth.
"""

from __future__ import annotations

import os
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from .config import Options, load_options
from .jobs import AUDIO_SUFFIXES, JobStore, Worker

STATIC = Path(__file__).resolve().parent / "static"
CHUNK = 1024 * 1024
EXPORTS = {"srt": ("out.srt", "application/x-subrip"), "json": ("result.json", "application/json"), "md": ("out.md", "text/markdown")}


def create_app(opt: Options | None = None, run=None, start_worker: bool = True) -> FastAPI:
    opt = opt or load_options()
    max_upload = int(os.getenv("APP_MAX_UPLOAD_MB", "200")) * 1024 * 1024
    store = JobStore(opt.data_dir)
    worker = Worker(store, opt, run=run)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store.recover_and_sweep()
        if start_worker:
            worker.start()
        yield
        worker.stop()

    app = FastAPI(title="KISPIP", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.store, app.state.worker = store, worker

    def _job_dir(job_id: str) -> Path:
        path = store.path(job_id)
        if path is None:
            raise HTTPException(404, "No such job")
        return path

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", media_type="text/html")

    @app.post("/jobs", status_code=202)
    async def upload(
        file: UploadFile = File(...),
        language: str = Form("auto"),
        speakers: str = Form(""),
    ):
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in AUDIO_SUFFIXES:
            raise HTTPException(415, "Unsupported file — try wav, m4a, mp3, ogg or flac")
        if language not in {"auto", "lt", "en"}:
            raise HTTPException(422, "language must be auto, lt or en")
        if speakers and (not speakers.isdigit() or not 1 <= int(speakers) <= 8):
            raise HTTPException(422, "speakers must be empty (auto) or 1–8")
        options = {"language": None if language == "auto" else language, "speakers": int(speakers) if speakers else None}
        job_id, target = store.create(file.filename or "audio", suffix, options)
        written = 0
        try:
            with open(target, "wb") as out:  # stream: never hold the upload in memory
                while chunk := await file.read(CHUNK):
                    written += len(chunk)
                    if written > max_upload:
                        raise HTTPException(413, f"File larger than {max_upload // (1024 * 1024)} MB")
                    out.write(chunk)
        except HTTPException:
            store.delete(job_id)
            raise
        if written == 0:
            store.delete(job_id)
            raise HTTPException(422, "The file is empty")
        worker.submit(job_id)
        return {"id": job_id}

    @app.get("/jobs/{job_id}")
    def status(job_id: str):
        _job_dir(job_id)
        meta = store.read_meta(job_id)
        if meta is None:
            raise HTTPException(404, "No such job")
        if meta.get("status") == "done":
            meta["result"] = store.read_result(job_id)
        meta.pop("options", None)
        return meta

    @app.post("/jobs/{job_id}/speakers")
    async def rename(job_id: str, request: Request):
        _job_dir(job_id)
        try:
            names = await request.json()
        except ValueError:
            raise HTTPException(422, "Body must be JSON: {\"SPEAKER_00\": \"Name\"}") from None
        if not isinstance(names, dict):
            raise HTTPException(422, "Body must be JSON: {\"SPEAKER_00\": \"Name\"}")
        try:
            result = store.rename_speakers(job_id, names)
        except KeyError:
            raise HTTPException(409, "The job has no result yet") from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        return {"speakers": result["speakers"]}

    @app.get("/jobs/{job_id}/export.{fmt}")
    def export(job_id: str, fmt: str):
        job_dir = _job_dir(job_id)
        if fmt not in EXPORTS:
            raise HTTPException(404, "Export must be srt, json or md")
        name, media = EXPORTS[fmt]
        path = job_dir / name
        if not path.is_file():
            raise HTTPException(404, "Not available for this job")
        meta = store.read_meta(job_id) or {}
        stem = re.sub(r"[^\w.-]+", "_", Path(meta.get("file") or "transcript").stem)[:60] or "transcript"
        return FileResponse(path, media_type=media, filename=f"{stem}.{fmt}")

    @app.delete("/jobs/{job_id}")
    def delete(job_id: str):
        _job_dir(job_id)
        store.delete(job_id)
        return JSONResponse({"deleted": job_id})

    return app


def main() -> None:
    import uvicorn

    port = int(os.getenv("APP_PORT", "8000"))
    print(f"KISPIP web UI on http://127.0.0.1:{port}  (Ctrl+C to stop)")
    uvicorn.run(create_app(), host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
