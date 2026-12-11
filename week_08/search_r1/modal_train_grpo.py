from pathlib import Path

import modal


SOURCE_DIR = Path(__file__).parent

REQUIREMENTS = (
    SOURCE_DIR.parent
    / "tiny-zero-lora"
    / "requirements.txt"
)

app = modal.App("week08-search-r1-grpo-training")

retrieval_volume = modal.Volume.from_name(
    "search-r1-retrieval"
)

model_volume = modal.Volume.from_name(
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
    .pip_install(
        "faiss-cpu==1.13.2",
        "numpy==2.3.5",
    )
    .env({
        "HF_HOME": "/data/huggingface",
        "PYTHONPATH": "/app",
    })
    .workdir("/app")
    .add_local_file(
        SOURCE_DIR / "retriever.py",
        "/app/retriever.py",
    )
)




agent_image = (
    image
    .add_local_file(
        SOURCE_DIR / "dataset.py",
        "/app/dataset.py",
    )
    .add_local_file(
        SOURCE_DIR / "metrics.py",
        "/app/metrics.py",
    )
    .add_local_file(
        SOURCE_DIR / "search_agent.py",
        "/app/search_agent.py",
    )
)


@app.cls(
    image=image,
    cpu=8,
    memory=(98304, 114688),
    timeout=300,
    scaledown_window=300,
    max_containers=1,
    volumes={
        "/retrieval": retrieval_volume,
        "/data": model_volume,
    },
)
class RetrieverService:

    @modal.enter()
    def initialize(self):
        from retriever import DenseRetriever

        self.retriever = DenseRetriever()

    @modal.method()
    def search(self, queries):
        return self.retriever.batch_search(
            queries,
            top_k=3,
        )




training_image = (
    agent_image
    .add_local_file(
        SOURCE_DIR / "training_rollout.py",
        "/app/training_rollout.py",
    )
    .add_local_file(
        SOURCE_DIR / "train_grpo.py",
        "/app/train_grpo.py",
    )
)


@app.function(
    image=training_image,
    gpu="B300",
    cpu=8,
    memory=32768,
    timeout=7200,
    volumes={
        "/data": model_volume,
    },
)
def train(
    steps: int = 5,
    run_name: str = "grpo-smoke-5",
):
    from train_grpo import train as run_training

    retriever = RetrieverService()

    result = run_training(
        retriever=retriever,
        steps=steps,
        run_name=run_name,
        checkpoint_commit=model_volume.commit,
    )

    model_volume.commit()

    return result
