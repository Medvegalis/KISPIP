import unittest

from app.asr import Seg
from app.lid import _classify, _pair_index, _window, pick_pair, resolve_und, smooth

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


class SmoothSpeakerTest(unittest.TestCase):
    def test_short_reply_from_another_speaker_is_not_smoothed(self):
        segs = [
            Seg(0.0, 3.0, "a", speaker="A", lang="lt"),
            Seg(3.0, 4.0, "yes", speaker="B", lang="en"),
            Seg(4.0, 7.0, "c", speaker="A", lang="lt"),
        ]
        smooth(segs)
        self.assertEqual([seg.lang for seg in segs], ["lt", "en", "lt"])


class PickPairTest(unittest.TestCase):
    def test_lithuanian_wins_when_it_dominates_the_pair(self):
        # top label was a third language, but lt clearly beats en
        self.assertEqual(pick_pair(0.009, 0.0004, 0.8), "lt")

    def test_close_call_stays_undecided(self):
        self.assertIsNone(pick_pair(0.4, 0.3, 0.8))

    def test_no_mass_at_all(self):
        self.assertIsNone(pick_pair(0.0, 0.0, 0.8))

    def test_ratio_of_two_near_zeros_is_ignored(self):
        # synthetic Lithuanian: P(lt) 0.0000, P(en) 0.0048 → not evidence for English
        self.assertIsNone(pick_pair(0.0, 0.0048, 0.8, min_mass=0.05))


class ResolveUndTest(unittest.TestCase):
    def test_und_takes_previous_resolved_label(self):
        segs = [Seg(0.0, 1.0, "a", lang="lt"), Seg(1.0, 2.0, "b"), Seg(2.0, 3.0, "c")]
        resolve_und(segs, fallback="en")
        self.assertEqual([seg.lang for seg in segs], ["lt", "lt", "lt"])

    def test_leading_und_takes_nearest_label_of_same_speaker(self):
        segs = [Seg(0.0, 1.0, "a"), Seg(1.0, 2.0, "b", lang="en")]
        resolve_und(segs, fallback="lt")
        self.assertEqual([seg.lang for seg in segs], ["en", "en"])

    def test_other_speakers_label_is_not_borrowed(self):
        # the prototype bug: A's Lithuanian turn after B's English one became English
        segs = [
            Seg(0.0, 3.0, "hello", speaker="B", lang="en"),
            Seg(3.0, 6.0, "labas", speaker="A"),
            Seg(6.0, 9.0, "kaip sekasi", speaker="A", lang="lt"),
        ]
        resolve_und(segs, fallback="und")
        self.assertEqual([seg.lang for seg in segs], ["en", "lt", "lt"])

    def test_speaker_without_any_label_takes_file_language(self):
        segs = [Seg(0.0, 1.0, "a", speaker="B", lang="en"), Seg(1.0, 2.0, "b", speaker="A")]
        resolve_und(segs, fallback="lt")
        self.assertEqual([seg.lang for seg in segs], ["en", "lt"])

    def test_without_diarization_only_the_file_language_is_used(self):
        segs = [Seg(0.0, 3.0, "hello", lang="en"), Seg(3.0, 6.0, "labas")]
        resolve_und(segs, fallback="lt", by_speaker=False)
        self.assertEqual([seg.lang for seg in segs], ["en", "lt"])

    def test_nearest_same_speaker_label_wins(self):
        segs = [
            Seg(0.0, 1.0, "a", lang="lt"),
            Seg(10.0, 11.0, "b"),
            Seg(11.5, 12.0, "c", lang="en"),
        ]
        resolve_und(segs)
        self.assertEqual(segs[1].lang, "en")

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

    def test_pair_index_reads_the_label_encoder(self):
        class Encoder:
            lab2ind = {"de: German": 0, "en: English": 20, "lt: Lithuanian": 56}

        class Hparams:
            label_encoder = Encoder()

        class Classifier:
            hparams = Hparams()

        self.assertEqual(_pair_index(Classifier()), {"en": 20, "lt": 56})
        self.assertIsNone(_pair_index(self.FakeClassifier([1.0])))

    def test_uncertain_window_stays_below_the_gate(self):
        _, confidence = _classify(self.FakeClassifier([0.2, 0.4, 0.4]), b"\x00\x00" * 32000)
        self.assertLess(confidence, 0.5)


@unittest.skipUnless(HAVE_TORCH, "numpy/torch not installed")
class TagLanguagesFlowTest(unittest.TestCase):
    """The decision order: VoxLingua top label → lt/en pair → Whisper → und."""

    def setUp(self):
        import wave

        from app import lid
        from tests import support

        self.lid = lid
        self.dir = support.make_dir("lid")
        self.addCleanup(support.remove_dir, self.dir)
        self.wav = self.dir / "in.wav"
        with wave.open(str(self.wav), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(16000)
            f.writeframes(b"\x00\x00" * 16000 * 12)
        self.original = (lid._load_classifier, lid._whisper_opinion)
        self.addCleanup(self._restore)

    def _restore(self):
        self.lid._load_classifier, self.lid._whisper_opinion = self.original

    def _classifier(self, rows):
        """rows: one probability vector per call, over [lt, en, pl]."""
        import torch

        class Encoder:
            lab2ind = {"lt: Lithuanian": 0, "en: English": 1, "pl: Polish": 2}

        class Hparams:
            label_encoder = Encoder()

        names = ["lt: Lithuanian", "en: English", "pl: Polish"]
        calls = iter(rows)

        class Classifier:
            hparams = Hparams()

            def classify_batch(self, audio):
                probs = torch.tensor([next(calls)])
                return torch.log(probs), None, None, [names[int(probs.argmax())]]

        return Classifier()

    def test_each_source_in_order(self):
        from app.config import Options

        rows = [
            [0.9, 0.05, 0.05],  # confident lt
            [0.09, 0.01, 0.90],  # "pl", but lt dominates the pair
            [0.01, 0.01, 0.98],  # pair undecided → Whisper says en
            [0.01, 0.01, 0.98],  # pair undecided, Whisper undecided → und
        ]
        self.lid._load_classifier = lambda opt: self._classifier(rows)
        answers = iter(["en", None])
        self.lid._whisper_opinion = lambda chunk, opt: next(answers)
        segs = [Seg(0, 3, "a", speaker="A"), Seg(3, 6, "b", speaker="B"),
                Seg(6, 9, "c", speaker="C"), Seg(9, 12, "d", speaker="D")]
        stats = self.lid.tag_languages(self.wav, segs, Options())
        self.assertEqual([seg.lang for seg in segs], ["lt", "lt", "en", "und"])
        self.assertEqual(stats, {"voxlingua": 1, "voxlingua_pair": 1, "whisper": 1, "und": 1})

    def test_whisper_check_can_be_switched_off(self):
        from app.config import Options

        self.lid._load_classifier = lambda opt: self._classifier([[0.01, 0.01, 0.98]])
        self.lid._whisper_opinion = lambda chunk, opt: self.fail("Whisper must not be asked")
        segs = [Seg(0, 3, "a")]
        self.lid.tag_languages(self.wav, segs, Options(lid_whisper_check=False))
        self.assertEqual(segs[0].lang, "und")


if __name__ == "__main__":
    unittest.main()
