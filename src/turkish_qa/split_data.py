import argparse
import json
import re
from dataclasses import asdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unicodedata import normalize
from urllib.parse import urlsplit

from turkish_qa.data import Example, load_examples
from turkish_qa.metrics import TURKISH_CASE

NEAR_DUPLICATE_THRESHOLD = 0.8
SPLIT_NAMES = ("train", "validation", "test")


def document_url(example: Example) -> str:
    url = urlsplit(example.source_url)
    if url.scheme != "https" or not url.hostname:
        raise ValueError(f"Expected an HTTPS source URL for {example.id}")
    # Sections of one page can share evidence, so strip the query and anchor.
    return url._replace(
        netloc=url.netloc.lower(), path=url.path.rstrip("/"), query="", fragment=""
    ).geturl()


def words(text: str) -> tuple[str, ...]:
    return tuple(
        re.findall(r"\w+", normalize("NFC", text).translate(TURKISH_CASE).lower())
    )


def passage_shingles(text: str) -> set[tuple[str, ...]]:
    tokens = words(text)
    if len(tokens) < 3:
        return {tokens}
    # Sliding triples preserve local word order when looking for copied passages.
    return set(zip(tokens, tokens[1:], tokens[2:]))


def passages_overlap(left: set[tuple[str, ...]], right: set[tuple[str, ...]]) -> bool:
    # Jaccard similarity is the fraction of distinct triples shared by both passages.
    return len(left & right) / len(left | right) >= NEAR_DUPLICATE_THRESHOLD


def split_examples(
    examples: list[Example],
    development: list[Example],
    *,
    seed: int,
    validation_groups: int,
    test_groups: int,
    fixed_sources: dict[str, str] | None = None,
) -> dict[str, list[Example]]:
    if validation_groups < 1 or test_groups < 1:
        raise ValueError("Validation and test each require at least one group")

    # The earlier baseline data was inspected to tune the prompt, so keep it separate.
    reserved_ids = {example.id for example in development}
    reserved_sources = {example.source_id for example in development}
    reserved_urls = {document_url(example) for example in development}
    reserved_passages = [passage_shingles(example.context) for example in development]

    source_urls = {}
    url_sources = {}
    seen_ids = set()
    qa_pairs = set()
    passages = []
    for example in examples:
        if example.id in seen_ids:
            raise ValueError(f"Duplicate example ID: {example.id}")
        seen_ids.add(example.id)
        url = document_url(example)
        if (
            example.id in reserved_ids
            or example.source_id in reserved_sources
            or url in reserved_urls
        ):
            raise ValueError(f"Reserved development example or source: {example.id}")
        source_id = example.source_id
        if (
            source_urls.setdefault(source_id, url) != url
            or url_sources.setdefault(url, source_id) != source_id
        ):
            raise ValueError(f"Inconsistent source ID or document URL: {example.id}")

        qa_pair = (words(example.context), words(example.question))
        if qa_pair in qa_pairs:
            raise ValueError(f"Duplicate question and passage: {example.id}")
        qa_pairs.add(qa_pair)

        shingles = passage_shingles(example.context)
        if any(passages_overlap(shingles, passage) for passage in reserved_passages):
            raise ValueError(
                f"Passage overlaps reserved development data: {example.id}"
            )
        passages.append((source_id, shingles))

    # Link documents transitively so chains of overlapping passages stay together.
    groups_by_source = {source: {source} for source in source_urls}
    for (left_source, left), (right_source, right) in combinations(passages, 2):
        left_group = groups_by_source[left_source]
        right_group = groups_by_source[right_source]
        if left_group is not right_group and passages_overlap(left, right):
            merged = left_group | right_group
            for source in merged:
                groups_by_source[source] = merged

    # Sort before the seeded shuffle so input order cannot change split membership.
    groups = sorted({tuple(sorted(group)) for group in groups_by_source.values()})
    fixed_sources = fixed_sources or {}
    assignments = {name: [] for name in SPLIT_NAMES}
    new_groups = []
    for group in groups:
        previous = {fixed_sources[source] for source in group if source in fixed_sources}
        if len(previous) > 1:
            raise ValueError(
                f"Overlapping sources bridge earlier splits: {', '.join(group)}"
            )
        if previous:
            # New evidence linked to an existing group inherits that group's split.
            assignments[previous.pop()].append(group)
        else:
            new_groups.append(group)

    evaluation_groups = validation_groups + test_groups
    if len(new_groups) <= evaluation_groups:
        raise ValueError(
            f"Need at least {evaluation_groups + 1} independent source groups"
        )
    Random(seed).shuffle(new_groups)
    assignments["train"].extend(new_groups[evaluation_groups:])
    assignments["validation"].extend(new_groups[test_groups:evaluation_groups])
    assignments["test"].extend(new_groups[:test_groups])

    ordered_examples = sorted(examples, key=lambda example: example.id)
    splits = {}
    for name, assigned_groups in assignments.items():
        sources = set().union(*assigned_groups)
        splits[name] = [
            example for example in ordered_examples if example.source_id in sources
        ]
    return splits


def load_previous_splits(
    directory: Path, development_sha256: str
) -> tuple[list[Example], dict[str, str], str]:
    manifest_data = (directory / "manifest.json").read_bytes()
    manifest = json.loads(manifest_data)
    if (
        not isinstance(manifest, dict)
        or manifest.get("development_sha256") != development_sha256
    ):
        raise ValueError("Development data differs from the previous split manifest")

    examples = []
    fixed_sources = {}
    for name in SPLIT_NAMES:
        data = (directory / f"{name}.jsonl").read_bytes()
        try:
            expected_hash = manifest["splits"][name]["sha256"]
        except (KeyError, TypeError) as error:
            raise ValueError(f"Missing checksum for previous {name} split") from error
        # Verify the exact earlier rows before using their membership as a constraint.
        if sha256(data).hexdigest() != expected_hash:
            raise ValueError(f"Checksum mismatch for previous {name} split")
        rows = load_examples(data)
        for row in rows:
            if fixed_sources.setdefault(row.source_id, name) != name:
                raise ValueError(
                    f"Source assigned to multiple previous splits: {row.source_id}"
                )
        examples.extend(rows)
    return examples, fixed_sources, sha256(manifest_data).hexdigest()


def write_splits(
    output_dir: Path, splits: dict[str, list[Example]], manifest: dict
) -> None:
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # Publish the directory only after all splits and their checksums are ready.
    with TemporaryDirectory(dir=output_dir.parent) as temporary:
        pending = Path(temporary) / "splits"
        pending.mkdir()
        split_metadata = {}
        for name, examples in splits.items():
            payload = "".join(
                json.dumps(asdict(example), ensure_ascii=False) + "\n"
                for example in examples
            ).encode("utf-8")
            (pending / f"{name}.jsonl").write_bytes(payload)
            split_metadata[name] = {
                "examples": len(examples),
                "source_ids": sorted({example.source_id for example in examples}),
                "sha256": sha256(payload).hexdigest(),
            }
        (pending / "manifest.json").write_text(
            json.dumps({**manifest, "splits": split_metadata}, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        pending.rename(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Split QA examples by source document."
    )
    parser.add_argument(
        "--data", type=Path, default=Path("data/examples/turkish_stdlib_pilot.jsonl")
    )
    parser.add_argument(
        "--development-data",
        type=Path,
        default=Path("data/examples/turkish_stdlib_dev.jsonl"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/pilot"))
    parser.add_argument(
        "--extend-from",
        type=Path,
        help="Preserve split assignments from this output directory.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-groups", type=int, default=2, help="New validation groups.")
    parser.add_argument("--test-groups", type=int, default=2, help="New test groups.")
    args = parser.parse_args()

    try:
        data = args.data.read_bytes()
        development_data = args.development_data.read_bytes()
        settings = {
            "seed": args.seed,
            "validation_groups": args.validation_groups,
            "test_groups": args.test_groups,
        }
        manifest = {
            **settings,
            "input_sha256": sha256(data).hexdigest(),
            "development_sha256": sha256(development_data).hexdigest(),
            "near_duplicate_threshold": NEAR_DUPLICATE_THRESHOLD,
        }
        examples = load_examples(data)
        fixed_sources = {}
        if args.extend_from:
            previous, fixed_sources, previous_digest = load_previous_splits(
                args.extend_from, manifest["development_sha256"]
            )
            examples.extend(previous)
            manifest["previous_manifest_sha256"] = previous_digest
        splits = split_examples(
            examples,
            load_examples(development_data),
            fixed_sources=fixed_sources,
            **settings,
        )
        write_splits(args.output_dir, splits, manifest)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Could not write data splits: {error}\n")

    for name, examples in splits.items():
        source_count = len({example.source_id for example in examples})
        print(f"{name}: {len(examples)} examples from {source_count} sources")
    print(f"Saved splits and manifest to {args.output_dir}.")


if __name__ == "__main__":
    main()
