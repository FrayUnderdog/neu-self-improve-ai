import modal

from pathlib import Path


SOURCE_DIR = Path(__file__).parent

REQUIREMENTS = (
    SOURCE_DIR.parent
    / "tiny-zero-lora"
    / "requirements.txt"
)

volume = modal.Volume.from_name(
    "llm-post-training"
)

image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.1.1-devel-ubuntu24.04",
        add_python="3.12",
    )
    .apt_install("libnuma1")
    .pip_install_from_requirements(
        str(REQUIREMENTS)
    )
    .env({
        "HF_HOME": "/data/huggingface",
        "PYTHONPATH": "/app",
    })
    .workdir("/app")
)



app = modal.App("week08-search-r1-prepare-training")


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=600,
    volumes={"/data": volume},
)
def prepare():
    import json
    import random
    from collections import Counter
    from pathlib import Path

    import pyarrow.parquet as pq

    from huggingface_hub import (
        HfApi,
        hf_hub_download,
    )

    repo = "PeterJinGo/nq_hotpotqa_train"
    seed = 42

    rng = random.Random(seed)

    revision = HfApi().dataset_info(repo).sha

    print("Dataset revision:", revision)

    path = hf_hub_download(
        repo_id=repo,
        repo_type="dataset",
        filename="train.parquet",
        revision=revision,
    )

    # Read only necessary columns.
    # Avoid train/test metadata schema conflicts.
    table = pq.read_table(
        path,
        columns=[
            "id",
            "question",
            "golden_answers",
            "data_source",
            "prompt",
        ],
    )

    print("Total training rows:", table.num_rows)

    groups = {
        "nq": [],
        "hotpotqa": [],
    }

    seen = set()

    for row in table.to_pylist():
        source = row["data_source"].lower()

        if source not in groups:
            continue

        question = row["question"].strip()
        answers = row["golden_answers"]

        if isinstance(answers, str):
            answers = [answers]

        answers = [
            a.strip()
            for a in (answers or [])
            if isinstance(a, str) and a.strip()
        ]

        if not question or not answers:
            continue

        # Prevent duplicate questions across splits.
        key = " ".join(question.lower().split())

        if key in seen:
            continue

        seen.add(key)

        groups[source].append({
            "id": str(row["id"]),
            "question": question,
            "answers": answers,
            "data_source": source,
            "official_prompt": row["prompt"],
        })

    train = []
    validation = []

    for source, rows in groups.items():
        rng.shuffle(rows)

        assert len(rows) >= 600

        train.extend(rows[:500])
        validation.extend(rows[500:600])

        print(
            source,
            "| available:", len(rows),
            "| train:", 500,
            "| validation:", 100,
        )

    rng.shuffle(train)
    rng.shuffle(validation)

    def question_keys(rows):
        return {
            " ".join(r["question"].lower().split())
            for r in rows
        }

    overlap = (
        question_keys(train)
        & question_keys(validation)
    )

    assert not overlap
    assert len(train) == 1000
    assert len(validation) == 200

    output = Path("/data/search_r1/training-data")

    output.mkdir(parents=True, exist_ok=True)

    for name, rows in [
        ("train", train),
        ("validation", validation),
    ]:
        with (output / f"{name}.jsonl").open(
            "w", encoding="utf-8"
        ) as f:
            for row in rows:
                f.write(
                    json.dumps(row, ensure_ascii=False)
                    + "\n"
                )

    summary = {
        "dataset": repo,
        "revision": revision,
        "source_split": "train",
        "seed": seed,
        "train_samples": len(train),
        "validation_samples": len(validation),
        "train_distribution": dict(Counter(
            r["data_source"] for r in train
        )),
        "validation_distribution": dict(Counter(
            r["data_source"] for r in validation
        )),
        "train_validation_overlap": len(overlap),
    }

    (output / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    volume.commit()

    print("\nFirst training sample:")
    print(json.dumps(train[0], indent=2))

    print("\nDataset summary:")
    print(json.dumps(summary, indent=2))

    print("Training dataset preparation passed.")

    return summary


@app.function(
    image=image,
    cpu=2,
    memory=4096,
    timeout=300,
)
def inspect_trainer():
    import inspect
    import importlib.metadata

    import trl
    from trl import GRPOConfig, GRPOTrainer

    print("=== Installed Versions ===")

    for package in [
        "torch",
        "transformers",
        "trl",
        "peft",
        "vllm",
    ]:
        print(
            package,
            importlib.metadata.version(package),
        )

    print("\n=== GRPOTrainer Signature ===")
    print(inspect.signature(GRPOTrainer.__init__))

    print("\n=== GRPO Configuration Fields ===")

    fields = GRPOConfig.__dataclass_fields__

    for name in [
        "use_vllm",
        "vllm_mode",
        "num_generations",
        "num_iterations",
        "beta",
        "max_completion_length",
        "loss_type",
        "gradient_checkpointing",
        "mask_truncated_completions",
        "vllm_importance_sampling_correction",
    ]:
        print(name, ":", name in fields)

    print("\n=== Custom Rollout / Mask Source ===")

    source = inspect.getsource(GRPOTrainer)
    lines = source.splitlines()

    keywords = [
        "self.rollout_func(",
        "env_mask",
        "tool_mask",
        "required_keys",
        "completion_mask",
        "rollout_func.__",
    ]

    selected = set()

    for i, line in enumerate(lines):
        if any(k in line for k in keywords):
            selected.update(
                range(
                    max(0, i - 2),
                    min(len(lines), i + 4),
                )
            )

    for i in sorted(selected):
        print(f"{i + 1}: {lines[i]}")

    print("\n=== PPO Availability ===")

    for name in ["PPOTrainer", "PPOConfig"]:
        try:
            getattr(trl, name)
            print(name, "available")
        except Exception as exc:
            print(name, "unavailable:", str(exc))

    print("\nTrainer inspection completed.")
