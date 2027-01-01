import argparse
import json
import tomllib
from hashlib import sha256
from pathlib import Path

from turkish_qa.baseline import write_report
from turkish_qa.run_multiseed import (
    CHECKPOINTS, OUTPUTS, SEEDS, rank_config, run_adapter, run_name,
)
from turkish_qa.summarize_multiseed import (
    METRICS, collect_reports, metric_statistics, read_judgments, review_items, score_runs,
    verify_paired_inputs,
)


LOW_CONFIG = Path("configs/qlora_rank8_lr1e4_v1.toml")
LOW_CHECKPOINTS = Path("checkpoints/qlora-lr-v1")
LOW_OUTPUTS = Path("outputs/qlora-lr-v1")
CONTROL_REVIEW = Path("results/qlora_multiseed_v1_review.json")


def run_comparison() -> tuple:
    # Check the original runs first so each new run has a verified control.
    examples, controls, training, validation, provenance = collect_reports(CHECKPOINTS, OUTPUTS)
    original = tomllib.loads(rank_config(8).read_text(encoding="utf-8"))
    lower = tomllib.loads(LOW_CONFIG.read_text(encoding="utf-8"))
    if original["learning_rate"] != 0.0002 or lower != {**original, "learning_rate": 0.0001}:
        raise ValueError("Only the rank-8 learning rate should change.")

    lower_reports = {}
    lower_training = {}
    for seed in SEEDS:
        name = run_name(8, seed)
        checkpoint = LOW_CHECKPOINTS / name
        output = LOW_OUTPUTS / f"{name}.json"
        run_adapter(LOW_CONFIG, seed, checkpoint, output)
        report = json.loads(output.read_bytes())
        trained = json.loads((checkpoint / "training.json").read_bytes())
        # Matching token counts at each step help detect changes to the batch sequence.
        for key in ("environment", "quantization"):
            if trained[key] != training[name][key]:
                raise ValueError(f"Training settings differ at seed {seed}: {key}")
        if [s["num_tokens"] for s in trained["steps"]] != [
            s["num_tokens"] for s in training[name]["steps"]
        ]:
            raise ValueError(f"Training token counts differ at seed {seed}")
        verify_paired_inputs(report, controls[name], name)
        lower_reports[name] = report
        lower_training[name] = trained
    return examples, controls, training, lower_reports, lower_training, validation, provenance


def rate_statistics(original: dict, lower: dict) -> dict:
    names = [run_name(8, seed) for seed in SEEDS]
    paired = {
        str(seed): {
            metric: lower[name][metric] - original[name][metric] for metric in METRICS
        }
        for seed, name in zip(SEEDS, names, strict=True)
    }
    # An outlier can move the mean, so require an improvement on a majority of seeds too.
    # Equal validation sizes let us compare integer counts and handle exact ties.
    changes = [
        lower[name]["counts"]["correct"] - original[name]["counts"]["correct"]
        for name in names
    ]
    wins = sum(change > 0 for change in changes)
    return {
        "by_rate": {
            "2e-4": metric_statistics([original[name] for name in names]),
            "1e-4": metric_statistics([lower[name] for name in names]),
        },
        "lower_minus_original_by_seed": paired,
        "lower_rate_wins": wins,
        "selected_rate": "1e-4" if sum(changes) > 0 and wins >= 2 else "2e-4",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare paired rank-8 learning rates.")
    parser.add_argument("--review", type=Path, help="Passage judgments for new answers only.")
    args = parser.parse_args()
    examples, controls, training, lower, lower_training, validation, provenance = run_comparison()
    original_bytes = CONTROL_REVIEW.read_bytes()
    judgments = read_judgments(original_bytes, validation, review_items(examples, controls))
    # Preserve prior labels for identical answers, including ones first seen at rank 16.
    novel = [
        row for row in review_items(examples, lower)
        if (row["id"], row["prediction"]) not in judgments
    ]
    if args.review is None:
        write_report(LOW_OUTPUTS / "review_items.json", {"items": novel})
        print(f"Saved {len(novel)} new answers for blinded passage review.")
        return

    review_bytes = args.review.read_bytes()
    judgments.update(read_judgments(review_bytes, validation, novel))
    original_runs = score_runs(examples, controls, training, judgments)
    lower_runs = score_runs(examples, lower, lower_training, judgments)
    summary = {
        **provenance,
        "validation_sha256": validation["validation_sha256"],
        "rubric_version": validation["rubric_version"],
        "control_review_sha256": sha256(original_bytes).hexdigest(),
        "review_sha256": sha256(review_bytes).hexdigest(),
        "rank": 8,
        "seeds": list(SEEDS),
        "runs": {
            "2e-4": {name: original_runs[name] for name in lower_runs},
            "1e-4": lower_runs,
        },
        **rate_statistics(original_runs, lower_runs),
    }
    write_report(LOW_OUTPUTS / "summary.json", summary)
    print(json.dumps(summary["by_rate"], indent=2))
    print(f"Selected rate: {summary['selected_rate']}")


if __name__ == "__main__":
    main()
