import re
import string


def normalize_answer(text: str) -> str:
    text = text.lower()

    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    text = re.sub(r"\b(a|an|the)\b", " ", text)

    return " ".join(text.split())


def exact_match(
    prediction: str,
    references: list[str]
) -> int:
    prediction = normalize_answer(prediction)

    return int(any(
        prediction == normalize_answer(ref)
        for ref in references
    ))


if __name__ == "__main__":
    assert exact_match(
        "The United Kingdom.",
        ["United Kingdom"]
    ) == 1

    assert exact_match(
        "UNITED KINGDOM",
        ["United Kingdom"]
    ) == 1

    assert exact_match(
        "London",
        ["United Kingdom"]
    ) == 0

    assert exact_match(
        "UK",
        ["United Kingdom", "UK"]
    ) == 1

    print("All Exact Match tests passed.")
