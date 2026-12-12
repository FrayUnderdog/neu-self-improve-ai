from collections import Counter

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download


DATASET_ID = "PeterJinGo/nq_hotpotqa_train"


def load_bamboogle(revision=None):
    # Load the test file directly to avoid schema conflicts
    # between the training and test splits.
    path = hf_hub_download(
        repo_id=DATASET_ID,
        repo_type="dataset",
        filename="test.parquet",
        revision=revision,
    )

    table = pq.read_table(
        path,
        columns=[
            "id",
            "question",
            "golden_answers",
            "data_source",
        ],
    )

    rows = table.to_pylist()

    print("Total test rows:", len(rows))

    sources = Counter(
        row["data_source"] for row in rows
    )

    print("Dataset distribution:", dict(sources))

    records = []

    for row in rows:
        if str(row["data_source"]).strip().lower() != "bamboogle":
            continue

        answers = row["golden_answers"]

        if isinstance(answers, str):
            answers = [answers]

        records.append({
            "id": row["id"],
            "question": row["question"],
            "answers": answers,
        })

    assert len(records) == 125, (
        f"Expected 125 Bamboogle questions, "
        f"got {len(records)}"
    )

    print("Bamboogle questions:", len(records))

    return records


if __name__ == "__main__":
    records = load_bamboogle()

    print("\nFirst sample:")
    print(records[0])

    print("\nDataset validation passed.")
