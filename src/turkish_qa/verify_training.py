import argparse
import json
import re
import tomllib
from pathlib import Path

from turkish_qa.data import Example, load_examples
from turkish_qa.split_data import document_url, passage_shingles, passages_overlap
from turkish_qa.verify_validation import checked_bytes


def verify_training(
    directory: Path, split_dir: Path, development_data: Path, validation_config: Path
) -> list[Example]:
    release = json.loads((directory / "manifest.json").read_bytes())
    training_meta = release["splits"]["train"]
    payload = checked_bytes(directory / "train.jsonl", training_meta["sha256"])
    examples = load_examples(payload)
    sources = {row.source_id for row in examples}
    if (
        len(examples) != training_meta["examples"]
        or sorted(sources) != training_meta["source_ids"]
    ):
        raise ValueError("Training example counts or source IDs do not match the manifest")

    # The validation release pins both its examples and the expanded split metadata.
    validation = tomllib.loads(validation_config.read_text(encoding="utf-8"))
    reserved_validation = release["reserved_validation"]
    if any(
        reserved_validation[key] != validation[key]
        for key in ("version", "validation_sha256")
    ):
        raise ValueError("Reserved validation metadata does not match the validation release")
    if release["expanded_manifest_sha256"] != validation["expanded_manifest_sha256"]:
        raise ValueError("Training and validation metadata name different expanded splits")
    expanded = json.loads(
        checked_bytes(split_dir / "manifest.json", release["expanded_manifest_sha256"])
    )
    splits = expanded["splits"]
    validation_sources = set(reserved_validation["source_ids"])
    if not set(splits["validation"]["source_ids"]).issubset(validation_sources):
        raise ValueError("The reserved validation source list omits earlier validation sources")
    # Use source IDs from metadata alone so evaluation files never enter training preparation.
    evaluation_sources = validation_sources | set(splits["test"]["source_ids"])
    if overlap := sources & evaluation_sources:
        raise ValueError(
            f"Training contains reserved evaluation sources: {', '.join(sorted(overlap))}"
        )

    original = checked_bytes(split_dir / "train.jsonl", splits["train"]["sha256"])
    # Keep both the original rows and their order traceable across dataset versions.
    if not original.endswith(b"\n") or not payload.startswith(original):
        raise ValueError("The snapshot must preserve the original training file as its prefix")
    original_rows = load_examples(original)
    additions = examples[len(original_rows) :]
    if not additions:
        raise ValueError("The training snapshot has no new examples")
    development = load_examples(
        checked_bytes(development_data, expanded["development_sha256"])
    )
    earlier_rows = [*original_rows, *development]
    prior_sources = {row.source_id for row in earlier_rows}
    prior_docs = {document_url(row) for row in earlier_rows}
    prior_ids = {row.id for row in earlier_rows}
    passages = [passage_shingles(row.context) for row in earlier_rows]

    for row in additions:
        document = document_url(row)
        module = row.source_id.removeprefix("python312-")
        # A stable mapping from source ID to official page closes the aliasing loophole.
        if (
            not row.source_id.startswith("python312-")
            or not re.fullmatch(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*", module)
            or document != f"https://docs.python.org/3.12/library/{module}.html"
        ):
            raise ValueError(
                f"Source ID does not match an official Python 3.12 page: {row.id}"
            )
        if (
            row.id in prior_ids
            or row.source_id in prior_sources
            or document in prior_docs
        ):
            raise ValueError(f"New training row reuses an earlier example or source: {row.id}")

        shingles = passage_shingles(row.context)
        if any(passages_overlap(shingles, previous) for previous in passages):
            raise ValueError(f"New training passage duplicates another passage: {row.id}")
        passages.append(shingles)
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the frozen training snapshot.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/examples/training-v1"))
    parser.add_argument("--split-dir", type=Path, default=Path("data/processed/expanded"))
    parser.add_argument(
        "--development-data", type=Path, default=Path("data/examples/turkish_stdlib_dev.jsonl")
    )
    parser.add_argument(
        "--validation-config", type=Path, default=Path("configs/validation_v1.toml")
    )
    args = parser.parse_args()

    try:
        examples = verify_training(
            args.data_dir, args.split_dir, args.development_data, args.validation_config
        )
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Could not verify training data: {error}\n")

    sources = {example.source_id for example in examples}
    print(f"Verified {args.data_dir}: {len(examples)} examples from {len(sources)} sources.")


if __name__ == "__main__":
    main()
