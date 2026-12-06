import time
import unittest

try:
    from fastapi.testclient import TestClient

    HAVE_WEB = True
except ImportError:  # fastapi / httpx are only needed for the web UI
    HAVE_WEB = False

from app import writers
from app.config import Options
from tests import support


def _fake_run(src, out_dir, opt, on_stage=None):
    on_stage("asr", 30)
    result = {
        "schema": 1,
        "file": src.name,
        "duration_s": 4.0,
        "created": "2026-12-06T20:00:00+02:00",
        "models": {"asr": "small/int8", "diar": "pyannote", "lid": "voxlingua107"},
        "timings_s": {"asr": 1.0},
        "speakers": [{"id": "SPEAKER_00", "label": "Speaker 1", "langs": ["lt"]}],
        "segments": [{"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00", "lang": "lt", "text": "Labas"}],
        "warnings": [],
        "language_seen": opt.language,
    }
    writers.write_all(result, out_dir)
    return result


def _failing_run(src, out_dir, opt, on_stage=None):
    from app.errors import AppError

    raise AppError("BAD_CODEC", "Unsupported file — try wav/m4a/mp3")


@unittest.skipUnless(HAVE_WEB, "fastapi/httpx not installed")
class WebTest(unittest.TestCase):
    def setUp(self):
        from app.web import create_app

        self.dir = support.make_dir("web")
        self.addCleanup(support.remove_dir, self.dir)
        self.run_fn = _fake_run
        self.app = create_app(Options(data_dir=self.dir), run=lambda *a, **k: self.run_fn(*a, **k))
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def _upload(self, name="meeting.m4a", data=b"audio bytes", **form):
        return self.client.post("/jobs", files={"file": (name, data)}, data=form)

    def _wait(self, job_id):
        for _ in range(100):
            meta = self.client.get(f"/jobs/{job_id}").json()
            if meta["status"] in {"done", "error"}:
                return meta
            time.sleep(0.02)
        self.fail("job did not finish")

    def test_index_is_served(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("Multilingual conversation transcriber", r.text)

    def test_upload_runs_to_done_and_passes_options(self):
        r = self._upload(language="lt", speakers="2")
        self.assertEqual(r.status_code, 202)
        meta = self._wait(r.json()["id"])
        self.assertEqual(meta["status"], "done")
        self.assertEqual(meta["result"]["segments"][0]["text"], "Labas")
        self.assertEqual(meta["result"]["language_seen"], "lt")
        self.assertNotIn("options", meta)

    def test_upload_is_deleted_after_processing(self):
        job_id = self._upload().json()["id"]
        self._wait(job_id)
        self.assertEqual(list(self.app.state.store.path(job_id).glob("upload.*")), [])

    def test_rename_rewrites_srt_and_md(self):
        job_id = self._upload().json()["id"]
        self._wait(job_id)
        r = self.client.post(f"/jobs/{job_id}/speakers", json={"SPEAKER_00": "Medas"})
        self.assertEqual(r.status_code, 200)
        self.assertIn("Medas: Labas", self.client.get(f"/jobs/{job_id}/export.srt").text)
        self.assertIn("Medas", self.client.get(f"/jobs/{job_id}/export.md").text)

    def test_rename_rejects_unknown_speakers_and_empty_names(self):
        job_id = self._upload().json()["id"]
        self._wait(job_id)
        self.assertEqual(self.client.post(f"/jobs/{job_id}/speakers", json={"SPEAKER_09": "X"}).status_code, 422)
        self.assertEqual(self.client.post(f"/jobs/{job_id}/speakers", json={"SPEAKER_00": "  "}).status_code, 422)

    def test_export_download_name_comes_from_the_upload(self):
        job_id = self._upload(name="Pokalbis 1.m4a").json()["id"]
        self._wait(job_id)
        r = self.client.get(f"/jobs/{job_id}/export.json")
        self.assertEqual(r.status_code, 200)
        self.assertIn("Pokalbis_1.json", r.headers["content-disposition"])

    def test_path_traversal_and_bad_ids_are_404(self):
        for bad in ["../../etc/passwd", "..%2F..%2Fetc%2Fpasswd", "ABC", "0" * 31, "g" * 32]:
            self.assertEqual(self.client.get(f"/jobs/{bad}").status_code, 404, bad)
        self.assertEqual(self.client.get(f"/jobs/{'0' * 32}").status_code, 404)

    def test_bad_extension_is_415_and_empty_file_is_422(self):
        self.assertEqual(self._upload(name="notes.txt").status_code, 415)
        self.assertEqual(self._upload(data=b"").status_code, 422)

    def test_bad_options_are_422(self):
        self.assertEqual(self._upload(language="de").status_code, 422)
        self.assertEqual(self._upload(speakers="12").status_code, 422)

    def test_pipeline_error_reaches_meta_as_code_and_sentence(self):
        self.run_fn = _failing_run
        meta = self._wait(self._upload().json()["id"])
        self.assertEqual(meta["status"], "error")
        self.assertEqual(meta["error"]["code"], "BAD_CODEC")
        self.assertEqual(meta["error"]["http"], 415)

    def test_delete_removes_the_job(self):
        job_id = self._upload().json()["id"]
        self._wait(job_id)
        self.assertEqual(self.client.delete(f"/jobs/{job_id}").status_code, 200)
        self.assertEqual(self.client.get(f"/jobs/{job_id}").status_code, 404)

    def test_jobs_left_running_by_a_stopped_server_become_errors(self):
        store = self.app.state.store
        job_id, _target = store.create("x.wav", ".wav", {})
        store.update_meta(job_id, status="running")
        store.recover_and_sweep()
        self.assertEqual(store.read_meta(job_id)["error"]["code"], "INTERRUPTED")


if __name__ == "__main__":
    unittest.main()
