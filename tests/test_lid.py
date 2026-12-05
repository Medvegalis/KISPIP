import unittest

from app.asr import Seg
from app.lid import _classify, _window, resolve_und, smooth

try:
    import numpy  # noqa: F401
    import torch  # noqa: F401

    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


class WindowTest(unittest.TestCase):
    def test_extends_into_same_speaker_neighbour(self):
        segs = [Seg(0.0, 1.0, "a", speaker="S0"), Seg(1.0, 3.0, "b", speaker="S0")]
        self.assertEqual(_window(segs, 0, 2.0), (0.0, 3.0))

    def test_does_not_cross_a_speaker_change(self):
        segs = [Seg(0.0, 1.0, "a", speaker="S0"), Seg(1.0, 3.0, "b", speaker="S1")]
        self.assertEqual(_window(segs, 0, 2.0), (0.0, 1.0))


class SmoothTest(unittest.TestCase):
    def test_short_island_between_equal_labels_is_corrected(self):
        segs = [
            Seg(0.0, 2.0, "a", lang="lt"),
            Seg(2.0, 3.2, "b", lang="en"),  # 1.2 s island
            Seg(3.2, 5.0, "c", lang="lt"),
        ]
        smooth(segs)
        self.assertEqual([seg.lang for seg in segs], ["lt", "lt", "lt"])

    def test_real_switch_is_left_alone(self):
        segs = [
            Seg(0.0, 3.0, "a", lang="lt"),  # long enough to be believable
            Seg(3.0, 6.0, "b", lang="en"),
            Seg(6.0, 7.0, "c", lang="lt"),
        ]
        smooth(segs)
        self.assertEqual([seg.lang for seg in segs], ["lt", "en", "lt"])

    def test_two_segments_do_not_crash(self):
        segs = [Seg(0.0, 1.0, "a", lang="lt"), Seg(1.0, 2.0, "b", lang="en")]
        smooth(segs)
        self.assertEqual([seg.lang for seg in segs], ["lt", "en"])


class ResolveUndTest(unittest.TestCase):
    def test_und_takes_previous_resolved_label(self):
        segs = [Seg(0.0, 1.0, "a", lang="lt"), Seg(1.0, 2.0, "b"), Seg(2.0, 3.0, "c")]
        resolve_und(segs, fallback="en")
        self.assertEqual([seg.lang for seg in segs], ["lt", "lt", "lt"])

    def test_leading_und_takes_file_language(self):
        segs = [Seg(0.0, 1.0, "a"), Seg(1.0, 2.0, "b", lang="en")]
        resolve_und(segs, fallback="lt")
        self.assertEqual([seg.lang for seg in segs], ["lt", "en"])

    def test_without_any_opinion_stays_und(self):
        segs = [Seg(0.0, 1.0, "a")]
        resolve_und(segs, fallback="und")
        self.assertEqual(segs[0].lang, "und")


@unittest.skipUnless(HAVE_TORCH, "numpy/torch not installed")
class ConfidenceTest(unittest.TestCase):
    """The classifier ends in log-softmax; gating on the raw score never fired (always < 0)."""

    class FakeClassifier:
        def __init__(self, probs):
            import torch

            self.log_probs = torch.log(torch.tensor([probs]))

        def classify_batch(self, audio):
            import torch

            return (
                self.log_probs,
                self.log_probs.max(dim=-1).values,
                torch.tensor([0]),
                ["lt: Lithuanian"],
            )

    def test_log_posterior_becomes_probability(self):
        label, confidence = _classify(self.FakeClassifier([0.9, 0.05, 0.05]), b"\x00\x00" * 32000)
        self.assertEqual(label, "lt")
        self.assertAlmostEqual(confidence, 0.9, places=4)
        self.assertGreater(confidence, 0.5)

    def test_uncertain_window_stays_below_the_gate(self):
        _, confidence = _classify(self.FakeClassifier([0.2, 0.4, 0.4]), b"\x00\x00" * 32000)
        self.assertLess(confidence, 0.5)


if __name__ == "__main__":
    unittest.main()
