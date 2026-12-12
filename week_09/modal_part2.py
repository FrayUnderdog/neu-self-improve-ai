import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent

cache_volume = modal.Volume.from_name(
    "leo-info7375-hf-cache",
    create_if_missing=True,
)

image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.1.1-devel-ubuntu24.04",
        add_python="3.12",
    )
    .apt_install("libnuma1")
    .pip_install_from_requirements(
        str(ROOT / "requirements.txt")
    )
    .env({
        "HF_HOME": "/cache/huggingface",
        "PYTHONPATH": "/app",
    })
    .workdir("/app")
)


app = modal.App("leo-info7375-week09-part2")

TRAIN_REPO = "BytedTsinghua-SIA/Enigmata-Data"
EVAL_REPO = "BytedTsinghua-SIA/Enigmata-Eval"

TRAIN_FILE = (
    "knights_and_knaves/en/train.jsonl"
)

DATA_DIR = Path("/cache/week09-part2")


@app.function(
    image=image,
    cpu=2,
    memory=4096,
    timeout=600,
    volumes={"/cache": cache_volume},
)
def prepare():
    from huggingface_hub import (
        HfApi,
        hf_hub_download,
    )

    import pyarrow.parquet as pq

    DATA_DIR.mkdir(
        parents=True, exist_ok=True
    )

    api = HfApi()

    train_revision = (
        api.dataset_info(TRAIN_REPO).sha
    )

    eval_revision = (
        api.dataset_info(EVAL_REPO).sha
    )

    print("Training revision:", train_revision)
    print("Evaluation revision:", eval_revision)

    train_path = hf_hub_download(
        repo_id=TRAIN_REPO,
        repo_type="dataset",
        filename=TRAIN_FILE,
        revision=train_revision,
    )

    train_rows = [
        json.loads(line)
        for line in Path(train_path).read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    assert train_rows

    print("Training rows:", len(train_rows))
    print("Training fields:", list(train_rows[0]))

    def save_jsonl(filename, rows):
        (DATA_DIR / filename).write_text(
            "".join(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    default=str,
                ) + "\n"
                for row in rows
            ),
            encoding="utf-8",
        )

    save_jsonl("raw-train.jsonl", train_rows)

    eval_counts = {}
    eval_fields = {}

    for difficulty in ["easy", "medium", "hard"]:

        filename = (
            f"knights_and_knaves_"
            f"{difficulty}.parquet"
        )

        path = hf_hub_download(
            repo_id=EVAL_REPO,
            repo_type="dataset",
            filename=filename,
            revision=eval_revision,
        )

        table = pq.read_table(path)

        rows = table.to_pylist()

        assert rows

        eval_counts[difficulty] = len(rows)
        eval_fields[difficulty] = (
            table.column_names
        )

        save_jsonl(
            f"raw-eval-{difficulty}.jsonl",
            rows,
        )

        print(
            "Evaluation:",
            difficulty,
            "| Rows:", len(rows),
            "| Fields:", table.column_names,
            flush=True,
        )

    manifest = {
        "dataset": "Enigmata",
        "task": "knights_and_knaves",
        "train_repo": TRAIN_REPO,
        "train_revision": train_revision,
        "eval_repo": EVAL_REPO,
        "eval_revision": eval_revision,
        "raw_train_samples": len(train_rows),
        "evaluation_counts": eval_counts,
        "training_fields": list(train_rows[0]),
        "evaluation_fields": eval_fields,
        "seed": 42,
    }

    (DATA_DIR / "raw-manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    cache_volume.commit()

    # Inspect training examples only.
    # Do not expose evaluation answers.
    print("\n=== Training Sample 1 ===")
    print(json.dumps(
        train_rows[0],
        ensure_ascii=False,
        indent=2,
    ))

    if len(train_rows) > 1:
        print("\n=== Training Sample 2 ===")
        print(json.dumps(
            train_rows[1],
            ensure_ascii=False,
            indent=2,
        ))

    print("\n=== Part 2 Data Manifest ===")
    print(json.dumps(manifest, indent=2))

    print("\nData preparation passed.")

    return manifest

# === Part 2 Logic Flow-GRPO ===
checkpoint_volume = modal.Volume.from_name('leo-info7375-week09-checkpoints')
results_volume = modal.Volume.from_name('leo-info7375-week09-results')
logic_image = image
for name in ('prompts.py','agent.py','part2_task.py','part2_agent.py','train_part2.py','evaluate_part2.py'):
    logic_image = logic_image.add_local_file(ROOT / 'agentflow' / name, '/app/' + name)

@app.function(image=logic_image, cpu=2, memory=4096, timeout=600, volumes={'/cache':cache_volume})
def normalize_data():
    from part2_task import prepare_normalized, test
    test()
    result=prepare_normalized()
    cache_volume.commit()
    return result

@app.function(image=logic_image, gpu='A100',cpu=4,memory=32768,timeout=14400,
              volumes={'/cache':cache_volume,'/checkpoints':checkpoint_volume})
def train_logic(steps: int=10,run_name: str='logic-part2-50',resume: bool=False):
    from train_part2 import train
    return train(steps,run_name,resume,checkpoint_volume.commit)

@app.function(image=logic_image,gpu='A100',cpu=4,memory=32768,timeout=14400,
              volumes={'/cache':cache_volume,'/checkpoints':checkpoint_volume,'/results':results_volume})
def evaluate_logic(method: str='all',split: str='validation',limit: int=5,run_name: str='logic-part2-50',steps: int=50):
    from evaluate_part2 import evaluate
    return evaluate(method,split,limit,run_name,steps,results_volume.commit)
