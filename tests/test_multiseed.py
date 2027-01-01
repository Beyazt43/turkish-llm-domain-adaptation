import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from turkish_qa.data import Example
from turkish_qa.run_multiseed import (
    RANKS, SEEDS, run_name, verify_predictions, verify_validation_separation,
)
from turkish_qa.summarize_multiseed import METRICS, rank_statistics, review_items, score_review


EXAMPLES = [
    Example(
        "a", "module", "https://example.org/module",
        "sample() seçilir.", "Hangi işlev?", "sample()",
    ),
    Example(
        "b", "module", "https://example.org/module",
        "Sonuç 07 olur.", "İki haneli sonuç?", "07",
    ),
    Example(
        "c", "module", "https://example.org/module",
        "Sonuç 5 olur.", "Sonuç?", "5",
    ),
]
ROWS = [
    {"id": "a", "reference": "sample()", "prediction": "sample"},
    {"id": "b", "reference": "07", "prediction": "7"},
    {"id": "c", "reference": "5", "prediction": "5"},
]


class MultiseedTests(unittest.TestCase):
    def test_actual_training_and_validation_must_be_disjoint(self):
        original = EXAMPLES[0]
        with self.assertRaisesRegex(ValueError, "share a source"):
            verify_validation_separation([original], [EXAMPLES[1]])
        alias = replace(original, source_id="another")
        with self.assertRaisesRegex(ValueError, "passages overlap"):
            verify_validation_separation([original], [alias])
        verify_validation_separation(
            [original], [replace(EXAMPLES[1], source_id="another")]
        )

    def test_review_items_deduplicate_across_models(self):
        reports = {"base": {"predictions": ROWS}, "rank8": {"predictions": ROWS}}
        items = review_items(EXAMPLES, reports)
        self.assertEqual([(row["id"], row["prediction"]) for row in items], [
            ("a", "sample"), ("b", "7")
        ])
        self.assertNotIn("model", items[0])

    def test_manual_judgments_preserve_strict_metrics(self):
        result = score_review(
            EXAMPLES, {"predictions": ROWS},
            {("a", "sample"): "correct", ("b", "7"): "incorrect"},
        )
        self.assertEqual(result["counts"], {"correct": 2, "partial": 0, "incorrect": 1})
        self.assertAlmostEqual(result["passage_correctness"], 2 / 3)
        self.assertAlmostEqual(result["exact_match"], 1 / 3)

    def test_statistics_pair_ranks_by_seed(self):
        runs = {}
        for rank in RANKS:
            for index, seed in enumerate(SEEDS):
                runs[run_name(rank, seed)] = {
                    **{metric: index / 4 + rank / 32 for metric in METRICS},
                    "peak_training_vram_gib": 3.0,
                    "peak_inference_vram_gib": 2.0,
                }
        stats = rank_statistics(runs)
        self.assertAlmostEqual(stats["by_rank"]["8"]["passage_correctness"]["mean"], 0.5)
        self.assertAlmostEqual(stats["by_rank"]["16"]["passage_correctness"]["sample_std"], 0.25)
        for seed in SEEDS:
            self.assertAlmostEqual(stats["rank16_minus_rank8_by_seed"][str(seed)]["token_f1"], 0.25)

    def test_existing_report_must_match_the_adapter_and_data(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "report.json"
            path.write_text(
                json.dumps({
                    "config": {"seed": 42}, "dataset": {"sha256": "validation-hash"},
                    "predictions": ROWS, "adapter": {"sha256": "adapter-hash"},
                }),
                encoding="utf-8",
            )
            verify_predictions(path, {"seed": 42}, "validation-hash", 3, "adapter-hash")
            with self.assertRaisesRegex(ValueError, "provenance differs"):
                verify_predictions(path, {"seed": 42}, "validation-hash", 3, "wrong")


if __name__ == "__main__":
    unittest.main()
