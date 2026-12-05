import json
import unittest

from app.writers import stamp, write_all
from tests import support

RESULT = {
    "schema": 1,
    "file": "meeting.m4a",
    "duration_s": 12.5,
    "created": "2026-12-04T20:10:00+02:00",
    "models": {"asr": "small/int8", "diar": "pyannote/speaker-diarization-3.1", "lid": "voxlingua107"},
    "timings_s": {"ingest": 1.0, "asr": 2.0, "diarize": 3.0, "lid": 0.1, "merge": 0.05},
    "speakers": [
        {"id": "SPEAKER_00", "label": "Speaker 1", "langs": ["lt"]},
        {"id": "SPEAKER_01", "label": "Medas", "langs": ["en"]},
    ],
    "segments": [
        {"start": 0.0, "end": 4.32, "speaker": "SPEAKER_00", "lang": "lt", "text": "Sveiki, pradedam. Čia ėmė."},
        {"start": 5.0, "end": 5.0, "speaker": "SPEAKER_01", "lang": "en", "text": "Hi\nthere"},
    ],
    "warnings": ["1 speaker detected"],
}


class WritersTest(unittest.TestCase):
    def setUp(self):
        self.dir = support.make_dir("writers")
        self.addCleanup(support.remove_dir, self.dir)
        self.paths = write_all(RESULT, self.dir)

    def test_three_files_are_written(self):
        self.assertEqual(set(self.paths), {"json", "srt", "md"})
        for path in self.paths.values():
            self.assertTrue(path.is_file(), path)

    def test_srt_format(self):
        srt = self.paths["srt"].read_text(encoding="utf-8")
        self.assertTrue(srt.startswith("1\n"), srt)
        self.assertIn("00:00:00,000 --> 00:00:04,320\nSpeaker 1: Sveiki, pradedam. Čia ėmė.", srt)
        self.assertIn("Medas: Hi there", srt)

    def test_srt_never_ends_before_it_starts(self):
        srt = self.paths["srt"].read_text(encoding="utf-8")
        self.assertIn("00:00:05,000 --> 00:00:05,010", srt)

    def test_json_schema_and_ordering(self):
        data = json.loads(self.paths["json"].read_text(encoding="utf-8"))
        expected = {
            "schema", "file", "duration_s", "created", "models",
            "timings_s", "speakers", "segments", "warnings",
        }
        self.assertEqual(set(data), expected)
        self.assertEqual(data["segments"], sorted(data["segments"], key=lambda seg: seg["start"]))
        self.assertEqual(set(data["segments"][0]), {"start", "end", "speaker", "lang", "text"})
        self.assertEqual(data["segments"][0]["text"], "Sveiki, pradedam. Čia ėmė.")

    def test_markdown_has_header_and_timestamp(self):
        md = self.paths["md"].read_text(encoding="utf-8")
        self.assertIn("# meeting.m4a", md)
        self.assertIn("**[00:00] Speaker 1 (lt):**", md)
        self.assertIn("**[00:05] Medas (en):**", md)

    def test_json_only_writes_one_file(self):
        out = write_all(RESULT, self.dir / "json-only", json_only=True)
        self.assertEqual(set(out), {"json"})


class StampTest(unittest.TestCase):
    def test_truncates_instead_of_rounding(self):
        self.assertEqual(stamp(4.327), "00:00:04,327")
        self.assertEqual(stamp(3600.5), "01:00:00,500")
        self.assertEqual(stamp(-1.0), "00:00:00,000")


if __name__ == "__main__":
    unittest.main()
