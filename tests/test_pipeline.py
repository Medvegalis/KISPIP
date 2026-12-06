import json
import unittest
import wave
from pathlib import Path

from app import pipeline
from app.asr import Seg
from app.config import Options
from app.diarize import Turn
from app.errors import AppError
from tests import support


def _fake_ingest(src, dst, max_duration_s=3600) -> float:
    with wave.open(str(dst), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes(b"\x00\x00" * 16000 * 7)
    return 7.0


def _fake_asr(wav, opt, on_progress=None):
    return [Seg(0.0, 2.0, "Sveiki, pradedam."), Seg(2.5, 4.0, "hello there")], "lt"


def _fake_diarize(wav, opt):
    return [Turn(0.0, 2.0, "SPEAKER_00"), Turn(2.0, 7.0, "SPEAKER_01")]


REDECODE_CALLS = []


def _fake_redecode(wav, segs, opt, decoded_as):
    REDECODE_CALLS.append(decoded_as)
    return 0


def _fake_lid(wav, segs, opt):
    for seg in segs:
        seg.lang = "lt" if seg.start < 2.0 else "en"


class PipelineTest(unittest.TestCase):
    """Real merge→writers on faked audio stages: no torch/wheels needed."""

    def setUp(self):
        self.dir = support.make_dir("pipeline")
        self.addCleanup(support.remove_dir, self.dir)
        self.src = self.dir / "meeting.m4a"
        self.src.write_bytes(b"ingest is faked in this test")
        self.original = (pipeline.to_wav16k, pipeline.transcribe, pipeline.diarize, pipeline.tag_languages, pipeline.redecode)
        REDECODE_CALLS.clear()
        pipeline.redecode = _fake_redecode
        pipeline.to_wav16k = _fake_ingest
        pipeline.transcribe = _fake_asr
        pipeline.diarize = _fake_diarize
        pipeline.tag_languages = _fake_lid
        self.addCleanup(self._restore)

    def _restore(self):
        (pipeline.to_wav16k, pipeline.transcribe, pipeline.diarize, pipeline.tag_languages,
         pipeline.redecode) = self.original

    def test_full_run_writes_three_files(self):
        out = self.dir / "out"
        result = pipeline.run(self.src, out, Options())
        self.assertEqual(result["schema"], 1)
        self.assertEqual(result["duration_s"], 7.0)
        self.assertEqual(len(result["segments"]), 2)
        self.assertEqual([s["speaker"] for s in result["segments"]], ["SPEAKER_00", "SPEAKER_01"])
        self.assertEqual([s["label"] for s in result["speakers"]], ["Speaker 1", "Speaker 2"])
        self.assertEqual(result["warnings"], [])
        self.assertEqual({p.name for p in out.iterdir()}, {"result.json", "out.srt", "out.md"})
        json.loads((out / "result.json").read_text(encoding="utf-8"))

    def test_speakers_are_assigned_before_lid(self):
        seen = []

        def recording_lid(wav, segs, opt):
            seen.extend(seg.speaker for seg in segs)

        pipeline.tag_languages = recording_lid
        pipeline.run(self.src, self.dir / "out", Options())
        self.assertEqual(seen, ["SPEAKER_00", "SPEAKER_01"])

    def test_asr_reports_progress(self):
        def asr_with_progress(wav, opt, on_progress=None):
            for fraction in (0.5, 1.0):
                on_progress(fraction)
            return [Seg(0.0, 2.0, "text")], "lt"

        seen = []
        pipeline.transcribe = asr_with_progress
        pipeline.run(self.src, self.dir / "out", Options(), on_stage=lambda name, pct: seen.append((name, pct)))
        self.assertIn(("asr", 30), seen)
        self.assertIn(("asr", 52), seen)

    def test_foreign_detected_language_is_warned_and_overridable(self):
        pipeline.transcribe = lambda wav, opt, on_progress=None: (
            [Seg(0.0, 2.0, "text")],
            opt.language or "ru",
        )
        pipeline.tag_languages = lambda wav, segs, opt: None
        result = pipeline.run(self.src, self.dir / "out", Options())
        self.assertTrue(any("--language lt" in w for w in result["warnings"]), result["warnings"])
        self.assertEqual([s["lang"] for s in result["segments"]], ["und"])

        forced = pipeline.run(self.src, self.dir / "out2", Options(language="lt"))
        self.assertEqual(forced["warnings"], [])
        self.assertEqual([s["lang"] for s in forced["segments"]], ["lt"])

    def test_missing_token_degrades_to_one_speaker(self):
        def no_token(wav, opt):
            raise AppError("NO_TOKEN", "HF_TOKEN missing")

        pipeline.diarize = no_token
        result = pipeline.run(self.src, self.dir / "out", Options())
        self.assertEqual({s["speaker"] for s in result["segments"]}, {"SPEAKER_00"})
        self.assertTrue(any("diarization skipped" in w for w in result["warnings"]), result["warnings"])

    def test_missing_lid_degrades_to_file_language(self):
        def no_lid(wav, segs, opt):
            raise AppError("LID_UNAVAILABLE", "speechbrain not installed")

        pipeline.tag_languages = no_lid
        result = pipeline.run(self.src, self.dir / "out", Options())
        self.assertEqual([s["lang"] for s in result["segments"]], ["lt", "lt"])
        self.assertTrue(any("language ID skipped" in w for w in result["warnings"]), result["warnings"])

    def test_no_speech_still_yields_a_valid_result(self):
        pipeline.transcribe = lambda wav, opt, on_progress=None: ([], "und")
        result = pipeline.run(self.src, self.dir / "out", Options())
        self.assertEqual(result["segments"], [])
        self.assertEqual(result["warnings"], ["no speech detected"])
        self.assertTrue((self.dir / "out" / "out.srt").is_file())

    def test_non_degradable_error_propagates(self):
        def broken(wav, opt):
            raise AppError("BAD_CODEC", "Unsupported file")

        pipeline.diarize = broken
        with self.assertRaises(AppError) as ctx:
            pipeline.run(self.src, self.dir / "out", Options())
        self.assertEqual(ctx.exception.code, "BAD_CODEC")

    def test_json_only(self):
        result = pipeline.run(self.src, self.dir / "out", Options(), json_only=True)
        self.assertTrue(result["segments"])
        self.assertEqual({p.name for p in (self.dir / "out").iterdir()}, {"result.json"})

    def test_keep_wav_leaves_input_wav(self):
        pipeline.run(self.src, self.dir / "out", Options(), keep_wav=True)
        self.assertTrue((self.dir / "out" / "input.wav").is_file())

    def test_wav_is_removed_without_keep(self):
        pipeline.run(self.src, self.dir / "out", Options())
        self.assertFalse((self.dir / "out" / "input.wav").exists())


if __name__ == "__main__":
    unittest.main()
