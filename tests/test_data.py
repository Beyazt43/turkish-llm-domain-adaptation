import json
import unittest
from collections import Counter
from pathlib import Path

from turkish_qa.data import build_messages, load_examples


ROOT = Path(__file__).resolve().parents[1]
RECORD = {
    "id": "example-01",
    "source_id": "topic",
    "source_url": "https://example.org/topic",
    "context": "Yanıt Bursa şehridir.",
    "question": "Hangi şehirden söz ediliyor?",
    "answer": "Bursa",
}


def jsonl(*records: dict) -> bytes:
    return "\n".join(json.dumps(record, ensure_ascii=False) for record in records).encode("utf-8")


class DataTests(unittest.TestCase):
    def test_development_set(self):
        path = ROOT / "data/examples/turkish_stdlib_dev.jsonl"
        examples = load_examples(path.read_bytes())
        self.assertEqual(len(examples), 20)
        self.assertEqual(sorted(Counter(example.source_id for example in examples).values()), [4] * 5)

    def test_rejects_duplicate_ids(self):
        with self.assertRaisesRegex(ValueError, "Duplicate example ID"):
            load_examples(jsonl(RECORD, RECORD))

    def test_rejects_reference_without_passage_evidence(self):
        with self.assertRaisesRegex(ValueError, "Reference answer must appear"):
            load_examples(jsonl({**RECORD, "answer": "İstanbul"}))

    def test_rejects_missing_field(self):
        record = RECORD.copy()
        del record["source_id"]
        with self.assertRaisesRegex(ValueError, "Invalid QA record on line 1"):
            load_examples(jsonl(record))

    def test_prompt_uses_passage_and_question_without_reference_label(self):
        example = load_examples(jsonl(RECORD))[0]
        messages = build_messages(example.context, example.question, "Metne dayanarak yanıtla.")
        self.assertEqual([message["role"] for message in messages], ["system", "user"])
        self.assertEqual(messages[1]["content"].count(example.answer), 1)
        self.assertIn(example.question, messages[1]["content"])


if __name__ == "__main__":
    unittest.main()
