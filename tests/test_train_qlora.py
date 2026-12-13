import json
import unittest
from dataclasses import asdict
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from turkish_qa.data import Example
from turkish_qa.train_qlora import load_training_split, tokenize_example


EXAMPLE = Example(
    id="sample-01",
    source_id="sample",
    source_url="https://example.org/sample",
    context="Ölçüm sonucu 12 olarak kaydedildi.",
    question="Kaydedilen sonuç nedir?",
    answer="12",
)


class StubTokenizer:
    eos_token_id = 99

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        self.template_options = kwargs
        return [1, 2, 3]

    def encode(self, text, **kwargs):
        self.encoded = (text, kwargs)
        return [4, 5]


class TrainQLoRATests(unittest.TestCase):
    def test_only_the_answer_and_stop_token_are_supervised(self):
        tokenizer = StubTokenizer()
        row = tokenize_example(tokenizer, EXAMPLE, "Kısa yanıt ver.", max_tokens=6)
        self.assertEqual(row["input_ids"], [1, 2, 3, 4, 5, 99])
        self.assertEqual(row["completion_mask"], [0, 0, 0, 1, 1, 1])
        self.assertEqual([message["role"] for message in tokenizer.messages], ["system", "user"])
        self.assertEqual(
            tokenizer.template_options,
            {"tokenize": True, "add_generation_prompt": True, "enable_thinking": False},
        )
        self.assertEqual(tokenizer.encoded, ("12", {"add_special_tokens": False}))

    def test_token_budget_includes_the_completion(self):
        with self.assertRaisesRegex(ValueError, "including the answer"):
            tokenize_example(StubTokenizer(), EXAMPLE, "Kısa yanıt ver.", max_tokens=5)

    @unittest.skipUnless(find_spec("trl"), "The TRL collator requires the train extra.")
    def test_trl_collator_masks_both_the_prompt_and_padding(self):
        from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

        row = tokenize_example(StubTokenizer(), EXAMPLE, "Kısa yanıt ver.", max_tokens=6)
        short = {"input_ids": [6, 7, 99], "completion_mask": [0, 1, 1]}
        collator = DataCollatorForLanguageModeling(
            pad_token_id=0, completion_only_loss=True
        )
        batch = collator([row, short])
        self.assertEqual(
            batch["labels"].tolist(),
            [[-100, -100, -100, 4, 5, 99], [-100, 7, 99, -100, -100, -100]],
        )

    def test_training_split_is_verified_without_evaluation_files(self):
        data = (json.dumps(asdict(EXAMPLE)) + "\n").encode("utf-8")
        digest = sha256(data).hexdigest()
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            train = directory / "train.jsonl"
            train.write_bytes(data)
            (directory / "manifest.json").write_text(
                json.dumps({"splits": {"train": {"sha256": digest}}}), encoding="utf-8"
            )

            rows, provenance = load_training_split(directory)
            self.assertEqual(rows, [EXAMPLE])
            self.assertEqual(provenance["train_sha256"], digest)

            train.write_bytes(data + b"\n")
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_training_split(directory)


if __name__ == "__main__":
    unittest.main()
