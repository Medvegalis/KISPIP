import unittest

from app.asr import Seg
from app.diarize import Turn
from app.merge import assign_speakers, coalesce


class AssignSpeakersTest(unittest.TestCase):
    def test_max_overlap_wins(self):
        segs = [Seg(2.0, 6.0, "text")]
        turns = [Turn(0.0, 3.0, "SPEAKER_00"), Turn(3.0, 10.0, "SPEAKER_01")]
        assign_speakers(segs, turns)
        self.assertEqual(segs[0].speaker, "SPEAKER_01")

    def test_gap_fallback_picks_nearest_turn(self):
        segs = [Seg(20.0, 21.0, "text")]
        turns = [Turn(0.0, 1.0, "SPEAKER_00"), Turn(30.0, 40.0, "SPEAKER_01")]
        assign_speakers(segs, turns)
        self.assertEqual(segs[0].speaker, "SPEAKER_01")

    def test_empty_diarization_means_single_speaker(self):
        segs = [Seg(0.0, 1.0, "a", speaker="SPEAKER_07"), Seg(1.0, 2.0, "b", speaker="SPEAKER_07")]
        assign_speakers(segs, [])
        self.assertEqual({seg.speaker for seg in segs}, {"SPEAKER_00"})


class CoalesceTest(unittest.TestCase):
    def test_same_speaker_and_lang_merges(self):
        segs = [Seg(0.0, 1.0, "labas", lang="lt"), Seg(1.5, 3.0, "rytas", lang="lt")]
        out = coalesce(segs, max_gap=0.8)
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0].start, out[0].end, out[0].text), (0.0, 3.0, "labas rytas"))

    def test_different_lang_does_not_merge(self):
        segs = [Seg(0.0, 1.0, "labas", lang="lt"), Seg(1.5, 3.0, "hi", lang="en")]
        self.assertEqual(len(coalesce(segs, max_gap=0.8)), 2)

    def test_gap_over_threshold_does_not_merge(self):
        segs = [Seg(0.0, 1.0, "labas", lang="lt"), Seg(2.0, 3.0, "rytas", lang="lt")]
        self.assertEqual(len(coalesce(segs, max_gap=0.8)), 2)

    def test_block_length_is_capped(self):
        # ASR emits back-to-back segments (0 s gap); without a cap a one-speaker file
        # collapses into one cue covering the whole recording
        segs = [Seg(i * 2.0, i * 2.0 + 2.0, f"w{i}", lang="lt") for i in range(12)]
        out = coalesce(segs, max_gap=0.8)
        self.assertGreater(len(out), 1)
        self.assertLessEqual(max(seg.end - seg.start for seg in out), 15.0)

    def test_input_is_not_mutated(self):
        segs = [Seg(0.0, 1.0, "a", lang="lt"), Seg(1.5, 3.0, "b", lang="lt")]
        coalesce(segs, max_gap=0.8)
        self.assertEqual((segs[0].end, segs[0].text), (1.0, "a"))


if __name__ == "__main__":
    unittest.main()
