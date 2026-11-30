import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Example:
    id: str
    source_id: str
    source_url: str
    context: str
    question: str
    answer: str


def load_examples(data: bytes) -> list[Example]:
    examples = []
    seen_ids = set()
    for line_number, line in enumerate(data.decode("utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            example = Example(**json.loads(line))
        except (TypeError, json.JSONDecodeError) as error:
            raise ValueError(f"Invalid QA record on line {line_number}: {error}") from error

        fields = (
            example.id,
            example.source_id,
            example.source_url,
            example.context,
            example.question,
            example.answer,
        )
        if any(not isinstance(value, str) or not value.strip() for value in fields):
            raise ValueError(f"Expected nonempty strings on line {line_number}")
        if example.id in seen_ids:
            raise ValueError(f"Duplicate example ID: {example.id}")
        # Extractive QA expects a reference answer that can be copied from the passage.
        if example.answer not in example.context:
            raise ValueError(f"Reference answer must appear in the passage: {example.id}")

        seen_ids.add(example.id)
        examples.append(example)

    if not examples:
        raise ValueError("The dataset has no QA examples")
    return examples


def build_messages(
    context: str, question: str, system_prompt: str
) -> list[dict[str, str]]:
    # Keep the reference label for scoring. The model gets the passage and question.
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Metin:\n{context}\n\nSoru: {question}"},
    ]
