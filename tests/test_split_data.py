import unittest
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from turkish_qa.data import Example, load_examples
from turkish_qa.split_data import (
    load_previous_splits,
    passage_shingles,
    passages_overlap,
    split_examples,
    write_splits,
)

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {"seed": 42, "validation_groups": 1, "test_groups": 1}


def example(source: str, context: str, number: int = 1) -> Example:
    return Example(
        id=f"{source}-{number}",
        source_id=source,
        source_url=f"https://example.org/{source}#part-{number}",
        context=context,
        question=f"{source} kaynağındaki {number}. örnek neyi anlatıyor?",
        answer=context.split()[0],
    )


class SplitDataTests(unittest.TestCase):
    def test_pilot_split_is_reproducible_and_source_disjoint(self):
        examples_dir = ROOT / "data/examples"
        pilot = load_examples(
            (examples_dir / "turkish_stdlib_pilot.jsonl").read_bytes()
        )
        development = load_examples(
            (examples_dir / "turkish_stdlib_dev.jsonl").read_bytes()
        )
        settings = {**SETTINGS, "validation_groups": 2, "test_groups": 2}
        splits = split_examples(pilot, development, **settings)
        self.assertEqual(
            splits, split_examples(list(reversed(pilot)), development, **settings)
        )
        self.assertEqual(
            {name: len(rows) for name, rows in splits.items()},
            {"train": 24, "validation": 6, "test": 6},
        )
        self.assertCountEqual(
            [example.id for rows in splits.values() for example in rows],
            [example.id for example in pilot],
        )
        sources = [{row.source_id for row in rows} for rows in splits.values()]
        sources.append({row.source_id for row in development})
        for left, right in combinations(sources, 2):
            self.assertTrue(left.isdisjoint(right))

    def test_links_near_duplicates_transitively_and_keeps_other_source_rows(self):
        passage = (
            "Ölçüm dosyasını açınca ilk olarak bütün satırlar okunur. "
            "Ardından dosyanın içindeki geçerli kayıtlar ayrı bir listeye eklenir. "
            "Bu işlem tamamlanınca birleştirilmiş kayıtların sayısı gösterilir ve kullanıcı "
            "aynı denemeyi farklı bir örnek üzerinde tekrarlayabilir."
        )
        middle = passage.replace("geçerli", "onaylı")
        last = middle.replace("denemeyi", "işlemi")
        self.assertTrue(
            passages_overlap(passage_shingles(passage), passage_shingles(middle))
        )
        self.assertTrue(
            passages_overlap(passage_shingles(middle), passage_shingles(last))
        )
        self.assertFalse(
            passages_overlap(passage_shingles(passage), passage_shingles(last))
        )
        linked = [
            example("one", passage),
            example("two", middle),
            example("three", last),
            example("one", "Başka bir bölüm", number=2),
        ]
        independent = [
            example("four", "Turuncu alan karenin köşesinde durur."),
            example("five", "Sinyal yalnızca etkin bağlantıyı kullanır."),
        ]
        splits = split_examples(linked + independent, [], **SETTINGS)
        self.assertTrue(any(set(linked).issubset(rows) for rows in splits.values()))
        with self.assertRaisesRegex(ValueError, "independent source groups"):
            split_examples(linked + independent[:1], [], **SETTINGS)

        expansion = linked + independent + [example("six", "Dosya boş bir dizinde saklanır.")]
        inherited = split_examples(expansion, [], fixed_sources={"one": "test"}, **SETTINGS)
        self.assertTrue(set(linked).issubset(inherited["test"]))
        with self.assertRaisesRegex(ValueError, "bridge earlier splits"):
            split_examples(
                expansion, [], fixed_sources={"one": "test", "three": "train"}, **SETTINGS
            )

    def test_expansion_keeps_all_pilot_examples_in_their_original_splits(self):
        examples_dir = ROOT / "data/examples"
        pilot = load_examples((examples_dir / "turkish_stdlib_pilot.jsonl").read_bytes())
        expansion = load_examples(
            (examples_dir / "turkish_stdlib_expansion.jsonl").read_bytes()
        )
        development = load_examples((examples_dir / "turkish_stdlib_dev.jsonl").read_bytes())
        original = split_examples(
            pilot, development, seed=42, validation_groups=2, test_groups=2
        )
        fixed_sources = {
            row.source_id: name for name, rows in original.items() for row in rows
        }
        extended = split_examples(
            pilot + expansion,
            development,
            seed=42,
            validation_groups=2,
            test_groups=4,
            fixed_sources=fixed_sources,
        )
        self.assertEqual(
            {name: len(rows) for name, rows in extended.items()},
            {"train": 60, "validation": 18, "test": 30},
        )
        for name, rows in original.items():
            self.assertTrue(set(rows).issubset(extended[name]))
        sources = [{row.source_id for row in rows} for rows in extended.values()]
        self.assertEqual(sorted(map(len, sources)), [4, 6, 14])
        for left, right in combinations(sources, 2):
            self.assertTrue(left.isdisjoint(right))

    def test_extension_checks_the_previous_dataset_and_output_hashes(self):
        splits = {
            "train": [example("one", "Bazı dosyalar büyüktür.")],
            "validation": [example("two", "Kayıt sayısı değişebilir.")],
            "test": [example("three", "Tüm satırlar okunur.")],
        }
        with TemporaryDirectory() as directory:
            previous = Path(directory) / "previous"
            write_splits(previous, splits, {"development_sha256": "original-hash"})
            rows, sources, _ = load_previous_splits(previous, "original-hash")
            self.assertCountEqual(rows, [row for group in splits.values() for row in group])
            self.assertEqual(sources, {"one": "train", "two": "validation", "three": "test"})
            with self.assertRaisesRegex(ValueError, "Duplicate example ID"):
                split_examples(
                    rows + [replace(example("fresh", "Yeni içerik."), id=rows[0].id)],
                    [],
                    fixed_sources=sources,
                    **SETTINGS,
                )

            with self.assertRaisesRegex(ValueError, "Development data differs"):
                load_previous_splits(previous, "different-hash")
            with (previous / "train.jsonl").open("ab") as file:
                file.write(b"\n")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch for previous train"):
                load_previous_splits(previous, "original-hash")

    def test_rejects_reserved_document_under_a_new_source_id(self):
        reserved = example("holdout", "Ayrılmış bir belge.")
        alias = replace(
            example("renamed", "Aynı belgenin başka bir kısmı."),
            source_url="https://EXAMPLE.ORG/holdout?display=compact#other-section",
        )
        with self.assertRaisesRegex(
            ValueError, "Reserved development example or source"
        ):
            split_examples([alias], [reserved], **SETTINGS)

    def test_rejects_reused_development_passage_under_a_new_document(self):
        reserved = example("holdout", "İŞLEM bittiğinde çıktı kaydedilir.")
        copy = example("new", "işlem bittiğinde çıktı kaydedilir!")
        with self.assertRaisesRegex(
            ValueError, "Passage overlaps reserved development data"
        ):
            split_examples([copy], [reserved], **SETTINGS)

    def test_rejects_relabelled_pilot_document(self):
        row = example("first", "Burada bir örnek bulunur.")
        alias = replace(
            example("second", "Farklı bir örnek."), source_url=row.source_url
        )
        with self.assertRaisesRegex(
            ValueError, "Inconsistent source ID or document URL"
        ):
            split_examples([row, alias], [], **SETTINGS)

    def test_rejects_duplicate_qa_records_with_different_ids(self):
        row = example("first", "Burada bir örnek bulunur.")
        with self.assertRaisesRegex(ValueError, "Duplicate question and passage"):
            split_examples([row, replace(row, id="first-2")], [], **SETTINGS)


if __name__ == "__main__":
    unittest.main()
