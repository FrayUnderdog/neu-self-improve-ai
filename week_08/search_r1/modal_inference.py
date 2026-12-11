from pathlib import Path

import modal


SOURCE_DIR = Path(__file__).parent

REQUIREMENTS = (
    SOURCE_DIR.parent
    / "tiny-zero-lora"
    / "requirements.txt"
)

app = modal.App("week08-search-r1")

volume = modal.Volume.from_name(
    "llm-post-training",
    create_if_missing=True,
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
    .add_local_file(
        SOURCE_DIR / "dataset.py",
        "/app/dataset.py",
    )
    .add_local_file(
        SOURCE_DIR / "metrics.py",
        "/app/metrics.py",
    )
    .add_local_file(
        SOURCE_DIR / "direct_inference.py",
        "/app/direct_inference.py",
    )
)


@app.function(
    image=image,
    gpu="A100",
    cpu=4,
    memory=16384,
    timeout=900,
    volumes={"/data": volume},
)
def direct(limit: int = 0):
    from direct_inference import evaluate

    result = evaluate(limit=limit)

    volume.commit()

    return result


@app.function(
    image=image,
    cpu=2,
    memory=4096,
    timeout=300,
    volumes={"/data": volume},
)
def check_dataset():
    from dataset import load_bamboogle

    records = load_bamboogle()

    print("\nFirst 3 samples:")

    for row in records[:3]:
        print(row)

    volume.commit()

    print("\nDataset validation passed.")

    return len(records)
