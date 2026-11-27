import unittest

from turkish_qa.metrics import score_answer


class MetricsTests(unittest.TestCase):
    def test_turkish_casing_and_unicode_normalization(self):
        self.assertEqual(score_answer("IŞIK İZİ", "ışık izi"), (1.0, 1.0))
        self.assertEqual(score_answer("I\u0307Z", "iz"), (1.0, 1.0))
        self.assertEqual(score_answer("I", "i"), (0.0, 0.0))

    def test_preserves_meaningful_technical_punctuation(self):
        self.assertEqual(score_answer("`json.load()`.", "json.load()"), (1.0, 1.0))
        self.assertEqual(score_answer("gz", ".gz"), (0.0, 0.0))
        self.assertEqual(score_answer("json load()", "json.load()"), (0.0, 0.0))

    def test_token_f1_counts_repeated_tokens(self):
        self.assertEqual(score_answer("sabit sabit", "sabit fark"), (0.0, 0.5))
        self.assertEqual(score_answer("", "sabit fark"), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
