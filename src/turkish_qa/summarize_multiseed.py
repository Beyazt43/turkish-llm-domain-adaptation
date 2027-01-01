import argparse
import json
import tomllib
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev

from turkish_qa.baseline import write_report
from turkish_qa.data import Example, load_examples
from turkish_qa.metrics import score_answer
from turkish_qa.run_multiseed import (
    BASELINE_CONFIG,
    CHECKPOINTS,
    OUTPUTS,
    RANKS,
    SEEDS,
    TRAINING,
    VALIDATION,
    VALIDATION_CONFIG,
    rank_config,
    run_name,
    verify_checkpoint,
    verify_predictions,
    verify_validation_separation,
)
from turkish_qa.train_qlora import load_training_split
from turkish_qa.verify_validation import checked_bytes


METRICS = ("passage_correctness", "exact_match", "token_f1")
LABELS = ("correct", "partial", "incorrect")


def review_items(
    examples: list[Example], reports: dict[str, dict]
) -> list[dict]:
    required = set()
    for report in reports.values():
        for row, example in zip(report["predictions"], examples, strict=True):
            if row["id"] != example.id or row["reference"] != example.answer:
                raise ValueError("Prediction rows must match the validation snapshot")
            if row["prediction"] != example.answer:
                required.add((example.id, row["prediction"]))
    by_id = {example.id: example for example in examples}
    # A shared judgment for identical answers keeps the rubric consistent across models.
    return [
        {
            "id": row_id,
            "context": by_id[row_id].context,
            "question": by_id[row_id].question,
            "reference": by_id[row_id].answer,
            "prediction": prediction,
        }
        for row_id, prediction in sorted(required)
    ]


def score_review(
    examples: list[Example], report: dict, judgments: dict[tuple[str, str], str]
) -> dict:
    counts = dict.fromkeys(LABELS, 0)
    scores = []
    for example, row in zip(examples, report["predictions"], strict=True):
        if row["id"] != example.id or row["reference"] != example.answer:
            raise ValueError("Prediction rows must match the validation snapshot")
        prediction = row["prediction"]
        # A literal reference match is directly supported by the reviewed passage.
        label = (
            "correct" if prediction == example.answer
            else judgments[(example.id, prediction)]
        )
        counts[label] += 1
        scores.append(score_answer(prediction, example.answer))
    return {
        "counts": counts,
        "passage_correctness": counts["correct"] / len(examples),
        "exact_match": mean(exact for exact, _ in scores),
        "token_f1": mean(f1 for _, f1 in scores),
    }


def metric_statistics(rows: list[dict]) -> dict:
    return {
        metric: {
            "mean": mean(row[metric] for row in rows),
            "sample_std": stdev(row[metric] for row in rows),
        }
        for metric in (*METRICS, "peak_training_vram_gib", "peak_inference_vram_gib")
    }


def rank_statistics(runs: dict[str, dict]) -> dict:
    ranks = {}
    for rank in RANKS:
        rows = [runs[run_name(rank, seed)] for seed in SEEDS]
        ranks[str(rank)] = metric_statistics(rows)
    # Within a seed, both ranks use the same initialization seed and input budget.
    paired = {
        str(seed): {
            metric: runs[run_name(16, seed)][metric] - runs[run_name(8, seed)][metric]
            for metric in METRICS
        }
        for seed in SEEDS
    }
    return {"by_rank": ranks, "rank16_minus_rank8_by_seed": paired}


def verify_paired_inputs(report: dict, control: dict, name: str) -> None:
    # Pairing requires the same prompts and sampling seeds, even when answers differ.
    if any(
        report[key] != control[key]
        for key in ("config", "inference_settings", "environment", "dataset")
    ):
        raise ValueError(f"Evaluation settings differ for {name}")
    for row, control_row in zip(report["predictions"], control["predictions"], strict=True):
        if any(
            row[key] != control_row[key]
            for key in ("id", "source_id", "question", "reference", "seed", "input_tokens")
        ):
            raise ValueError(f"Paired inputs differ for {name}")


def collect_reports(checkpoints: Path, outputs: Path) -> tuple:
    validation_config = tomllib.loads(VALIDATION_CONFIG.read_text(encoding="utf-8"))
    validation_sha = validation_config["validation_sha256"]
    examples = load_examples(checked_bytes(VALIDATION, validation_sha))
    training, provenance = load_training_split(TRAINING)
    verify_validation_separation(training, examples)
    baseline = tomllib.loads(BASELINE_CONFIG.read_text(encoding="utf-8"))
    base_path = outputs / "base.json"
    verify_predictions(base_path, baseline, validation_sha, len(examples), None)
    reports = {"base": json.loads(base_path.read_bytes())}
    training_reports = {}
    for seed in SEEDS:
        for rank in RANKS:
            name = run_name(rank, seed)
            config = tomllib.loads(rank_config(rank).read_text(encoding="utf-8"))
            config["seed"] = seed
            adapter = checkpoints / name
            adapter_sha = verify_checkpoint(
                adapter, config, baseline, provenance, len(training)
            )
            path = outputs / f"{name}.json"
            verify_predictions(path, baseline, validation_sha, len(examples), adapter_sha)
            reports[name] = json.loads(path.read_bytes())
            training_reports[name] = json.loads((adapter / "training.json").read_bytes())

        left = training_reports[run_name(8, seed)]["steps"]
        right = training_reports[run_name(16, seed)]["steps"]
        if (
            [step["num_tokens"] for step in left]
            != [step["num_tokens"] for step in right]
        ):
            raise ValueError(f"Ranks consumed different token counts at seed {seed}")

    for name, report in reports.items():
        verify_paired_inputs(report, reports["base"], name)

    return examples, reports, training_reports, validation_config, provenance


def main() -> None:
    parser = argparse.ArgumentParser(description="Review and summarize the multi-seed comparison.")
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINTS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS)
    parser.add_argument("--review", type=Path, help="JSON file of blinded passage judgments.")
    args = parser.parse_args()
    examples, reports, training, validation_config, provenance = collect_reports(
        args.checkpoint_dir, args.output_dir
    )
    items = review_items(examples, reports)
    if args.review is None:
        write_report(args.output_dir / "review_items.json", {"items": items})
        print(f"Saved {len(items)} distinct non-literal answers for blinded review.")
        return

    review_bytes = args.review.read_bytes()
    judgments = read_judgments(review_bytes, validation_config, items)
    runs = score_runs(examples, reports, training, judgments)
    summary = {
        **provenance,
        "validation_sha256": validation_config["validation_sha256"],
        "rubric_version": validation_config["rubric_version"],
        "review_sha256": sha256(review_bytes).hexdigest(),
        "seeds": list(SEEDS),
        "runs": runs,
        **rank_statistics(runs),
    }
    write_report(args.output_dir / "summary.json", summary)
    print(json.dumps(summary["by_rank"], indent=2))


def read_judgments(
    review_bytes: bytes, validation_config: dict, items: list[dict]
) -> dict[tuple[str, str], str]:
    review = json.loads(review_bytes)
    if any(
        review[key] != validation_config[key]
        for key in ("rubric_version", "validation_sha256")
    ):
        raise ValueError("Judgments must use the frozen validation data and rubric")
    judgments = {}
    for row in review["judgments"]:
        key = (row["id"], row["prediction"])
        if (
            key in judgments
            or row["label"] not in LABELS
            or not row["reason"].strip()
        ):
            raise ValueError(f"Invalid or duplicate judgment: {key}")
        judgments[key] = row["label"]
    required = {(row["id"], row["prediction"]) for row in items}
    if set(judgments) != required:
        raise ValueError("Judgments must cover every distinct non-literal answer exactly once")

    return judgments


def score_runs(
    examples: list[Example], reports: dict, training: dict, judgments: dict
) -> dict:
    runs = {}
    for name, report in reports.items():
        scored = score_review(examples, report, judgments)
        if any(scored[metric] != report["summary"][metric] for metric in METRICS[1:]):
            raise ValueError(f"Recomputed metrics differ for {name}")
        scored["peak_inference_vram_gib"] = report["summary"]["peak_vram_bytes"] / 2**30
        if name in training:
            scored["peak_training_vram_gib"] = (
                training[name]["summary"]["peak_allocated_vram_bytes"] / 2**30
            )
        runs[name] = scored
    return runs


if __name__ == "__main__":
    main()
