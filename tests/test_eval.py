import math
import unittest

from eval.eval import code_switch_recall, evaluate, lid_accuracy, speaker_attribution, wer, wer_by_language

LABELS = [
    {"start": 0.0, "end": 4.0, "speaker": "A", "lang": "lt", "text": "Labas, kaip sekasi?"},
    {"start": 4.0, "end": 8.0, "speaker": "B", "lang": "en", "text": "Fine, thanks."},
    {"start": 8.0, "end": 12.0, "speaker": "A", "lang": "lt", "text": "Puiku."},
]


class WerTest(unittest.TestCase):
    def test_identical_text_is_zero_and_punctuation_is_ignored(self):
        self.assertEqual(wer("Labas, kaip sekasi?", "labas kaip sekasi"), 0.0)

    def test_diacritics_count(self):
        self.assertAlmostEqual(wer("ačiū labai", "aciu labai"), 0.5)

    def test_insertions_deletions_substitutions(self):
        self.assertAlmostEqual(wer("a b c d", "a x c d e"), 0.5)  # 1 sub + 1 ins over 4 words

    def test_errors_are_charged_to_the_reference_words_language(self):
        hyp = "labas kaip sekasi fine thanks pui ku"  # "puiku" split: 1 sub + 1 ins, both lt
        by_lang = wer_by_language(LABELS, hyp)
        self.assertAlmostEqual(by_lang["en"], 0.0)
        self.assertAlmostEqual(by_lang["lt"], 2 / 4)


class AttributionTest(unittest.TestCase):
    def test_best_permutation_maps_label_speakers(self):
        predicted = [
            {"start": 0.0, "end": 4.0, "speaker": "SPEAKER_01", "lang": "lt", "text": ""},
            {"start": 4.0, "end": 8.0, "speaker": "SPEAKER_00", "lang": "en", "text": ""},
            {"start": 8.0, "end": 12.0, "speaker": "SPEAKER_01", "lang": "lt", "text": ""},
        ]
        accuracy, mapping = speaker_attribution(LABELS, predicted)
        self.assertEqual(accuracy, 1.0)
        self.assertEqual(mapping, {"A": "SPEAKER_01", "B": "SPEAKER_00"})

    def test_one_predicted_speaker_gets_the_larger_share(self):
        predicted = [{"start": 0.0, "end": 12.0, "speaker": "SPEAKER_00", "lang": "lt", "text": ""}]
        accuracy, mapping = speaker_attribution(LABELS, predicted)
        self.assertAlmostEqual(accuracy, 8 / 12)
        self.assertEqual(mapping, {"A": "SPEAKER_00", "B": None})


class LanguageTest(unittest.TestCase):
    def test_lid_and_switch_recall(self):
        predicted = [
            {"start": 0.0, "end": 8.0, "speaker": "S", "lang": "lt", "text": ""},  # covers B too: wrong
            {"start": 8.0, "end": 12.0, "speaker": "S", "lang": "lt", "text": ""},
        ]
        self.assertAlmostEqual(lid_accuracy(LABELS, predicted)[0], 2 / 3)
        recall, n = code_switch_recall(LABELS, predicted)
        self.assertEqual(n, 2)  # lt→en and en→lt
        self.assertAlmostEqual(recall, 0.5)

    def test_no_switches_is_nan_not_zero(self):
        recall, n = code_switch_recall(LABELS[:1], [])
        self.assertEqual(n, 0)
        self.assertTrue(math.isnan(recall))


class EvaluateTest(unittest.TestCase):
    def test_report_has_every_metric(self):
        result = {"segments": [dict(s, speaker="SPEAKER_00") for s in LABELS]}
        report = evaluate(result, {"segments": LABELS}, "Labas, kaip sekasi? Fine, thanks. Puiku.")
        self.assertEqual(report["wer"], 0.0)
        self.assertEqual(report["lid_accuracy"], 1.0)
        for key in ("wer_lt", "wer_en", "speaker_attribution", "code_switch_recall"):
            self.assertIn(key, report)


if __name__ == "__main__":
    unittest.main()
