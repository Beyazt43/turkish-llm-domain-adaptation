from collections import Counter
from unicodedata import normalize


TURKISH_CASE = str.maketrans({"I": "ı", "İ": "i"})
EDGE_PUNCTUATION = ",!?:;\"'…“”‘’`"


def answer_tokens(text: str) -> list[str]:
    text = normalize("NFC", text).translate(TURKISH_CASE).lower()
    tokens = [
        word.lstrip(EDGE_PUNCTUATION).rstrip(EDGE_PUNCTUATION + ".") for word in text.split()
    ]
    return [token for token in tokens if token]


def score_answer(prediction: str, reference: str) -> tuple[float, float]:
    predicted = answer_tokens(prediction)
    expected = answer_tokens(reference)
    exact_match = float(predicted == expected)
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    total = len(predicted) + len(expected)
    token_f1 = 2 * overlap / total if total else 1.0
    return exact_match, token_f1
