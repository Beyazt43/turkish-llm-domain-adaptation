import unittest

from turkish_qa.compare_learning_rates import rate_statistics
from turkish_qa.run_multiseed import SEEDS, run_name


def runs(counts: tuple[int, int, int]) -> dict:
    return {
        run_name(8, seed): {
            "counts": {"correct": count},
            "passage_correctness": count / 58,
            "exact_match": 0.8,
            "token_f1": 0.9,
            "peak_training_vram_gib": 3.0,
            "peak_inference_vram_gib": 2.0,
        }
        for seed, count in zip(SEEDS, counts, strict=True)
    }


class LearningRateTests(unittest.TestCase):
    def test_selection_requires_both_a_higher_mean_and_two_wins(self):
        original = runs((50, 50, 50))
        for counts, expected in [
            ((51, 51, 49), "1e-4"),
            ((51, 51, 48), "2e-4"),
            ((51, 51, 47), "2e-4"),
            ((53, 49, 49), "2e-4"),
            ((51, 50, 50), "2e-4"),
        ]:
            with self.subTest(counts=counts):
                stats = rate_statistics(original, runs(counts))
                self.assertEqual(stats["selected_rate"], expected)

    def test_comparison_pairs_by_seed(self):
        stats = rate_statistics(runs((50, 52, 54)), runs((52, 51, 54)))
        self.assertEqual(stats["lower_rate_wins"], 1)
        for seed, change in zip(SEEDS, (2, -1, 0), strict=True):
            delta = stats["lower_minus_original_by_seed"][str(seed)]
            self.assertAlmostEqual(delta["passage_correctness"], change / 58)


if __name__ == "__main__":
    unittest.main()
