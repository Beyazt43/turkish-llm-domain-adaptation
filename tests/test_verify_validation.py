import json
import unittest
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from turkish_qa.data import Example
from turkish_qa.verify_validation import verify_validation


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


class VerifyValidationTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.split_dir = directory / "expanded"
        self.split_dir.mkdir()
        self.development = directory / "dev.jsonl"
        self.snapshot = directory / "validation-v1.jsonl"
        self.train = example("csv", "Alanlar virgülle ayrılır.")
        self.original = example("decimal", "Hassasiyet bir bağlamda belirlenir.")
        self.new = example("time", "Sistem saati farklı bir değer gösterebilir.")

        train_data = jsonl(self.train)
        original_data = jsonl(self.original)
        dev_data = jsonl(example("pathlib", "Yol bir dosyayı gösterir."))
        (self.split_dir / "train.jsonl").write_bytes(train_data)
        (self.split_dir / "validation.jsonl").write_bytes(original_data)
        self.development.write_bytes(dev_data)
        manifest = {
            "development_sha256": sha256(dev_data).hexdigest(),
            "splits": {
                "train": {"sha256": sha256(train_data).hexdigest()},
                "validation": {"sha256": sha256(original_data).hexdigest()},
                "test": {"source_ids": ["python312-math"]},
            },
        }
        raw_manifest = json.dumps(manifest).encode("utf-8")
        (self.split_dir / "manifest.json").write_bytes(raw_manifest)
        self.config = {"expanded_manifest_sha256": sha256(raw_manifest).hexdigest()}

    def freeze(self, *rows: Example) -> None:
        data = jsonl(*rows)
        self.snapshot.write_bytes(data)
        self.config["validation_sha256"] = sha256(data).hexdigest()

    def verify(self) -> list[Example]:
        return verify_validation(
            self.snapshot, self.split_dir, self.development, self.config
        )

    def test_verifies_without_a_test_file(self):
        self.freeze(self.original, self.new)
        self.assertEqual(self.verify(), [self.original, self.new])
        self.assertFalse((self.split_dir / "test.jsonl").exists())

    def test_rejects_new_rows_from_existing_or_held_out_documents(self):
        for module in ("csv", "decimal", "pathlib", "math"):
            with self.subTest(module=module):
                row = replace(
                    example(module, "Yeni bir örnekte başka bir sonuç ölçülür."),
                    id=f"{module}-02",
                )
                self.freeze(self.original, row)
                with self.assertRaisesRegex(ValueError, "reuses an earlier example or source"):
                    self.verify()

    def test_rejects_a_held_out_document_under_another_source_id(self):
        renamed = replace(
            self.new, source_url="https://docs.python.org/3.12/library/math.html#math.prod"
        )
        self.freeze(self.original, renamed)
        with self.assertRaisesRegex(ValueError, "Source ID does not match"):
            self.verify()

    def test_rejects_a_duplicate_passage_under_a_new_document(self):
        copy = replace(self.new, context=self.train.context, answer=self.train.answer)
        self.freeze(self.original, copy)
        with self.assertRaisesRegex(ValueError, "duplicates another passage"):
            self.verify()

    def test_rejects_drift_even_when_the_changed_file_still_parses(self):
        self.freeze(self.original, self.new)
        self.snapshot.write_bytes(self.snapshot.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            self.verify()

    def test_preserves_the_original_validation_prefix(self):
        self.freeze(self.new, self.original)
        with self.assertRaisesRegex(ValueError, "original validation file as its prefix"):
            self.verify()


if __name__ == "__main__":
    unittest.main()
