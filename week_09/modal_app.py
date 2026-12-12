from pathlib import Path

import modal


ROOT = Path(__file__).parent
SOURCE_DIR = ROOT / "agentflow"

app = modal.App("leo-info7375-week09")

cache_volume = modal.Volume.from_name(
    "leo-info7375-hf-cache",
    create_if_missing=True,
)

results_volume = modal.Volume.from_name(
    "leo-info7375-week09-results",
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
    cpu=4,
    memory=8192,
    timeout=1800,
    volumes={"/cache": cache_volume},
)
def prepare():
    from huggingface_hub import snapshot_download
    from dataset import load_bamboogle

    model_path = snapshot_download(
        repo_id="Qwen/Qwen2.5-7B-Instruct",
        allow_patterns=[
            "*.json",
            "*.safetensors",
            "*.txt",
            "*.model",
            "*.jinja",
        ],
    )

    print("Model cached:", model_path)

    records = load_bamboogle()

    assert len(records) == 125

    cache_volume.commit()

    print("Model and dataset preparation passed.")

    return len(records)


@app.function(
    image=image,
    gpu="A100",
    cpu=4,
    memory=32768,
    timeout=1800,
    volumes={
        "/cache": cache_volume,
        "/results": results_volume,
    },
)
def direct(
    limit: int = 5,
    batch_size: int = 4,
):
    from direct_inference import evaluate

    result = evaluate(
        limit=limit,
        batch_size=batch_size,
    )

    cache_volume.commit()
    results_volume.commit()

    return result


# AgentFlow modules
agent_image = (
    image
    .add_local_file(
        SOURCE_DIR / "prompts.py",
        "/app/prompts.py",
    )
    .add_local_file(
        SOURCE_DIR / "tools.py",
        "/app/tools.py",
    )
    .add_local_file(
        SOURCE_DIR / "agent.py",
        "/app/agent.py",
    )
    .add_local_file(
        SOURCE_DIR / "evaluate.py",
        "/app/evaluate.py",
    )
)


@app.function(
    image=agent_image,
    cpu=1,
    memory=2048,
    timeout=120,
    volumes={"/cache": cache_volume},
)
def search_test():
    from tools import wikipedia_search

    result = wikipedia_search(
        "Guido van Rossum"
    )

    print(result)

    assert len(result) > 100
    assert "van Rossum" in result

    cache_volume.commit()

    print("Wikipedia search test passed.")


@app.function(
    image=agent_image,
    gpu="A100",
    cpu=4,
    memory=32768,
    timeout=7200,
    volumes={
        "/cache": cache_volume,
        "/results": results_volume,
    },
)
def agentflow(
    limit: int = 5,
    max_turns: int = 3,
):
    from evaluate import evaluate

    def commit():
        cache_volume.commit()
        results_volume.commit()

    try:
        return evaluate(
            limit=limit,
            max_turns=max_turns,
            checkpoint_commit=commit,
        )
    finally:
        commit()

# === Week 9 Flow-GRPO ===
checkpoint_volume = modal.Volume.from_name(
    "leo-info7375-week09-checkpoints", create_if_missing=True
)

flow_image = agent_image.add_local_file(
    SOURCE_DIR / "train_flow_grpo.py", "/app/train_flow_grpo.py"
)

@app.function(image=flow_image, cpu=4, memory=8192, timeout=1800,
              volumes={"/cache": cache_volume})
def prepare_flow_data():
    from train_flow_grpo import prepare_training_data
    result = prepare_training_data()
    cache_volume.commit()
    return result

@app.function(image=flow_image, gpu="A100", cpu=4, memory=32768,
              timeout=14400, volumes={"/cache": cache_volume,
                                       "/checkpoints": checkpoint_volume})
def train_flow(steps: int = 5, run_name: str = "flow-smoke", resume: bool = False):
    from train_flow_grpo import train
    def commit():
        cache_volume.commit()
        checkpoint_volume.commit()
    return train(steps, run_name, resume, commit)

@app.function(image=flow_image, gpu="A100", cpu=4, memory=32768,
              timeout=7200, volumes={"/cache": cache_volume,
                                      "/checkpoints": checkpoint_volume,
                                      "/results": results_volume})
def evaluate_flow(run_name: str = "flow-part1-50", steps: int = 50, limit: int = 5):
    import json
    import re
    from evaluate import evaluate
    assert re.fullmatch(r"[A-Za-z0-9_-]+", run_name)
    adapter = Path(f"/checkpoints/part1/{run_name}/checkpoint-{steps:04d}")
    assert (adapter / "COMPLETE").is_file()
    manifest = json.loads(Path("/cache/week09-training/manifest.json").read_text())
    def commit():
        cache_volume.commit()
        results_volume.commit()
    result = evaluate(limit=limit, max_turns=3, adapter_path=str(adapter),
                      checkpoint_commit=commit, model_revision=manifest["model_revision"],
                      dataset_revision=manifest["dataset_revision"])
    commit()
    return result
