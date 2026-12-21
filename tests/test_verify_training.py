import json
import unittest
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from turkish_qa.data import Example
from turkish_qa.train_qlora import load_training_split
from turkish_qa.verify_training import verify_training


def example(module: str, context: str) -> Example:
    return Example(
        id=f"{module}-01",
        source_id=f"python312-{module}",
        source_url=f"https://docs.python.org/3.12/library/{module}.html#topic",
        context=context,
        question="Metindeki açıklama nedir?",
        answer=context.split()[0],
    )


def jsonl(*rows: Example) -> bytes:
    return "".join(json.dumps(asdict(row)) + "\n" for row in rows).encode("utf-8")


class VerifyTrainingTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.split_dir = directory / "expanded"
        self.split_dir.mkdir()
        self.release = directory / "training-v1"
        self.release.mkdir()
        self.development = directory / "dev.jsonl"
        self.validation_config = directory / "validation_v1.toml"
        self.original = example("csv", "Alanlar virgülle ayrılır.")
        self.dev_example = example("pathlib", "Yol bir dosyayı gösterir.")
        self.new = example("logging", "Kayıt önem düzeyiyle işaretlenir.")
        original_data = jsonl(self.original)
        dev_data = jsonl(self.dev_example)
        (self.split_dir / "train.jsonl").write_bytes(original_data)
        self.development.write_bytes(dev_data)
        expanded_manifest = json.dumps(
            {
                "development_sha256": sha256(dev_data).hexdigest(),
                "splits": {
                    "train": {"sha256": sha256(original_data).hexdigest()},
                    "validation": {"source_ids": ["python312-decimal"]},
                    "test": {"source_ids": ["python312-math"]},
                },
            }
        ).encode("utf-8")
        (self.split_dir / "manifest.json").write_bytes(expanded_manifest)
        self.expanded_digest = sha256(expanded_manifest).hexdigest()
        self.validation_config.write_text(
            'version = "validation-v1"\n'
            'validation_sha256 = "fixture-validation-hash"\n'
            f'expanded_manifest_sha256 = "{self.expanded_digest}"\n',
            encoding="utf-8",
        )

    def freeze(self, *rows: Example, validation_sha="fixture-validation-hash") -> None:
        payload = jsonl(*rows)
        (self.release / "train.jsonl").write_bytes(payload)
        manifest = {
            "expanded_manifest_sha256": self.expanded_digest,
            "reserved_validation": {
                "version": "validation-v1",
                "validation_sha256": validation_sha,
                "source_ids": ["python312-contextlib", "python312-decimal"],
            },
            "splits": {
                "train": {
                    "sha256": sha256(payload).hexdigest(),
                    "examples": len(rows),
                    "source_ids": sorted({row.source_id for row in rows}),
                }
            },
        }
        (self.release / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def verify(self) -> list[Example]:
        return verify_training(
            self.release, self.split_dir, self.development, self.validation_config
        )

    def test_verifies_and_loads_for_training_with_no_evaluation_files(self):
        self.freeze(self.original, self.new)
        self.assertEqual(self.verify(), [self.original, self.new])
        self.assertEqual(load_training_split(self.release)[0], [self.original, self.new])
        self.assertFalse((self.split_dir / "validation.jsonl").exists())
        self.assertFalse((self.split_dir / "test.jsonl").exists())

    def test_rejects_examples_from_validation_and_test_sources(self):
        for module in ("contextlib", "decimal", "math"):
            with self.subTest(module=module):
                self.freeze(self.original, example(module, "Yeni bilgi burada yer alır."))
                with self.assertRaisesRegex(ValueError, "reserved evaluation sources"):
                    self.verify()

    def test_rejects_a_relabelled_evaluation_document(self):
        alias = replace(
            self.new, source_url="https://docs.python.org/3.12/library/contextlib.html#copy"
        )
        self.freeze(self.original, alias)
        with self.assertRaisesRegex(ValueError, "Source ID does not match"):
            self.verify()

    def test_rejects_a_duplicate_of_the_development_passage(self):
        clone = replace(self.new, context=self.dev_example.context, answer=self.dev_example.answer)
        self.freeze(self.original, clone)
        with self.assertRaisesRegex(ValueError, "duplicates another passage"):
            self.verify()

    def test_rejects_changes_to_the_training_checksum(self):
        self.freeze(self.original, self.new)
        data = self.release / "train.jsonl"
        data.write_bytes(data.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            self.verify()

    def test_rejects_changes_to_the_reserved_validation_hash(self):
        self.freeze(self.original, self.new, validation_sha="wrong")
        with self.assertRaisesRegex(ValueError, "does not match the validation release"):
            self.verify()

    def test_preserves_the_original_training_prefix(self):
        self.freeze(self.new, self.original)
        with self.assertRaisesRegex(ValueError, "original training file as its prefix"):
            self.verify()


if __name__ == "__main__":
    unittest.main()
