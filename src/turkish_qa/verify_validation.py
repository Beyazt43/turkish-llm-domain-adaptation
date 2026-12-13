import argparse
import json
import re
import tomllib
from hashlib import sha256
from pathlib import Path

from turkish_qa.data import Example, load_examples
from turkish_qa.split_data import document_url, passage_shingles, passages_overlap


def checked_bytes(path: Path, digest: str) -> bytes:
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {path}")
    return data


def verify_validation(
    snapshot: Path, split_dir: Path, development_data: Path, config: dict
) -> list[Example]:
    payload = checked_bytes(snapshot, config["validation_sha256"])
    manifest = json.loads(
        checked_bytes(split_dir / "manifest.json", config["expanded_manifest_sha256"])
    )
    splits = manifest["splits"]
    original = checked_bytes(
        split_dir / "validation.jsonl", splits["validation"]["sha256"]
    )
    # Keep the earlier validation cases, in order, so scores remain traceable.
    if not original.endswith(b"\n") or not payload.startswith(original):
        raise ValueError("The snapshot must preserve the original validation file as its prefix")
    examples = load_examples(payload)
    original_count = len(load_examples(original))
    additions = examples[original_count:]
    if not additions:
        raise ValueError("The validation snapshot has no new examples")

    training = load_examples(
        checked_bytes(split_dir / "train.jsonl", splits["train"]["sha256"])
    )
    development = load_examples(
        checked_bytes(development_data, manifest["development_sha256"])
    )
    earlier_rows = [*examples[:original_count], *training, *development]
    # Held-out source IDs come from metadata. The verifier never opens test.jsonl.
    reserved_sources = set(splits["test"]["source_ids"])
    reserved_sources.update(row.source_id for row in earlier_rows)
    reserved_ids = {row.id for row in earlier_rows}
    reserved_docs = {document_url(row) for row in earlier_rows}
    passages = [passage_shingles(row.context) for row in earlier_rows]

    for row in additions:
        document = document_url(row)
        module = row.source_id.removeprefix("python312-")
        # Binding each source ID to its official page prevents relabelling a reserved page.
        if (
            not row.source_id.startswith("python312-")
            or not re.fullmatch(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*", module)
            or document != f"https://docs.python.org/3.12/library/{module}.html"
        ):
            raise ValueError(
                f"Source ID does not match an official Python 3.12 page: {row.id}"
            )
        if (
            row.id in reserved_ids
            or row.source_id in reserved_sources
            or document in reserved_docs
        ):
            raise ValueError(
                f"New validation row reuses an earlier example or source: {row.id}"
            )

        shingles = passage_shingles(row.context)
        if any(passages_overlap(shingles, previous) for previous in passages):
            raise ValueError(f"New validation passage duplicates another passage: {row.id}")
        passages.append(shingles)
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify a frozen validation snapshot.")
    parser.add_argument("--config", type=Path, default=Path("configs/validation_v1.toml"))
    parser.add_argument(
        "--data", type=Path, default=Path("data/examples/turkish_stdlib_validation_v1.jsonl")
    )
    parser.add_argument("--split-dir", type=Path, default=Path("data/processed/expanded"))
    parser.add_argument(
        "--development-data", type=Path, default=Path("data/examples/turkish_stdlib_dev.jsonl")
    )
    args = parser.parse_args()

    try:
        config = tomllib.loads(args.config.read_text(encoding="utf-8"))
        examples = verify_validation(
            args.data, args.split_dir, args.development_data, config
        )
        version = config["version"]
        rubric = config["rubric_version"]
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Could not verify validation data: {error}\n")

    sources = {example.source_id for example in examples}
    print(
        f"Verified {version}: {len(examples)} examples from {len(sources)} sources. "
        f"Rubric: {rubric}"
    )


if __name__ == "__main__":
    main()
