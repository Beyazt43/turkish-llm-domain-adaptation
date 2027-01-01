import argparse
import json
import subprocess
import sys
import tomllib
from hashlib import sha256
from pathlib import Path

from turkish_qa.data import Example, load_examples
from turkish_qa.split_data import passage_shingles, passages_overlap
from turkish_qa.train_qlora import load_training_split
from turkish_qa.verify_training import verify_training
from turkish_qa.verify_validation import checked_bytes


SEEDS = (42, 43, 44)
RANKS = (8, 16)
TRAINING = Path("data/examples/training-v1")
VALIDATION = Path("data/examples/turkish_stdlib_validation_v1.jsonl")
VALIDATION_CONFIG = Path("configs/validation_v1.toml")
BASELINE_CONFIG = Path("configs/baseline.toml")
CHECKPOINTS = Path("checkpoints/qlora-multiseed-v1")
OUTPUTS = Path("outputs/qlora-multiseed-v1")


def rank_config(rank: int) -> Path:
    return Path(f"configs/qlora_rank{rank}_training_v1.toml")


def run_name(rank: int, seed: int) -> str:
    return f"rank{rank}-seed{seed}"


def verify_validation_separation(training: list[Example], validation: list[Example]) -> None:
    if {row.source_id for row in training} & {row.source_id for row in validation}:
        raise ValueError("The frozen training and validation sets share a source.")
    # With the frozen validation data now in use, audit passage overlap too.
    training_passages = [passage_shingles(row.context) for row in training]
    for row in validation:
        shingles = passage_shingles(row.context)
        if any(passages_overlap(shingles, passage) for passage in training_passages):
            raise ValueError(f"Training and validation passages overlap: {row.id}")


def run_module(module: str, *args: str) -> None:
    # Separate processes release all GPU allocations between experiments.
    subprocess.run([sys.executable, "-m", module, *args], check=True)


def verify_checkpoint(
    directory: Path, config: dict, baseline: dict, provenance: dict, count: int
) -> str:
    report = json.loads((directory / "training.json").read_bytes())
    if (
        report["config"] != config
        or report["base_model"] != baseline["model"]
        or report["system_prompt"] != baseline["system_prompt"]
        or report["dataset"] != {**provenance, "train_examples": count}
        or report["summary"]["optimizer_steps"] != config["max_steps"]
    ):
        raise ValueError(f"Checkpoint provenance differs from the planned run: {directory}")
    return sha256((directory / "adapter_model.safetensors").read_bytes()).hexdigest()


def verify_predictions(
    path: Path, baseline: dict, validation_sha: str, count: int, adapter_sha: str | None
) -> None:
    report = json.loads(path.read_bytes())
    if (
        report["config"] != baseline
        or report["dataset"]["sha256"] != validation_sha
        or len(report["predictions"]) != count
        or report.get("adapter", {}).get("sha256") != adapter_sha
    ):
        raise ValueError(f"Evaluation provenance differs from the planned run: {path}")


def run_adapter(
    config_path: Path, seed: int, checkpoint: Path, report: Path
) -> None:
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    config["seed"] = seed
    baseline = tomllib.loads(BASELINE_CONFIG.read_text(encoding="utf-8"))
    training, provenance = load_training_split(TRAINING)
    validation_sha = tomllib.loads(
        VALIDATION_CONFIG.read_text(encoding="utf-8")
    )["validation_sha256"]
    validation = load_examples(checked_bytes(VALIDATION, validation_sha))
    if not checkpoint.exists():
        print(f"Training {checkpoint}", flush=True)
        run_module(
            "turkish_qa.train_qlora",
            "--config", str(config_path),
            "--seed", str(seed),
            "--data-dir", str(TRAINING),
            "--output-dir", str(checkpoint),
        )
    adapter_sha = verify_checkpoint(
        checkpoint, config, baseline, provenance, len(training)
    )
    if not report.exists():
        print(f"Evaluating {checkpoint}", flush=True)
        run_module(
            "turkish_qa.baseline",
            "--config", str(BASELINE_CONFIG),
            "--data", str(VALIDATION),
            "--adapter", str(checkpoint),
            "--output", str(report),
        )
    verify_predictions(report, baseline, validation_sha, len(validation), adapter_sha)


def run_experiment(checkpoints: Path, outputs: Path) -> None:
    training = verify_training(
        TRAINING,
        Path("data/processed/expanded"),
        Path("data/examples/turkish_stdlib_dev.jsonl"),
        VALIDATION_CONFIG,
    )
    validation_config = tomllib.loads(VALIDATION_CONFIG.read_text(encoding="utf-8"))
    validation_sha = validation_config["validation_sha256"]
    validation = load_examples(checked_bytes(VALIDATION, validation_sha))
    verify_validation_separation(training, validation)
    baseline = tomllib.loads(BASELINE_CONFIG.read_text(encoding="utf-8"))
    configs = {
        rank: tomllib.loads(rank_config(rank).read_text(encoding="utf-8"))
        for rank in RANKS
    }
    # Rank is the experimental variable, so all remaining settings must agree.
    left, right = (configs[rank] for rank in RANKS)
    if (
        {k: v for k, v in left.items() if k != "lora"}
        != {k: v for k, v in right.items() if k != "lora"}
        or {k: v for k, v in left["lora"].items() if k not in {"rank", "alpha"}}
        != {k: v for k, v in right["lora"].items() if k not in {"rank", "alpha"}}
    ):
        raise ValueError("The rank configs must share all settings except rank and alpha.")
    for rank, config in configs.items():
        batch = config["micro_batch_size"] * config["gradient_accumulation_steps"]
        if (
            config["max_steps"] * batch != 2 * len(training)
            or config["lora"]["rank"] != rank
            or config["lora"]["alpha"] != 2 * rank
        ):
            raise ValueError("Expected two passes and fixed LoRA scaling for each rank.")

    # The decoding seed comes from the baseline config, independent of training seed.
    base_report = outputs / "base.json"
    if not base_report.exists():
        run_module(
            "turkish_qa.baseline",
            "--config", str(BASELINE_CONFIG),
            "--data", str(VALIDATION),
            "--output", str(base_report),
        )
    verify_predictions(base_report, baseline, validation_sha, len(validation), None)

    for seed in SEEDS:
        for rank in RANKS:
            name = run_name(rank, seed)
            run_adapter(
                rank_config(rank), seed, checkpoints / name, outputs / f"{name}.json"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run paired multi-seed QLoRA experiments.")
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINTS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS)
    args = parser.parse_args()
    run_experiment(args.checkpoint_dir, args.output_dir)


if __name__ == "__main__":
    main()
