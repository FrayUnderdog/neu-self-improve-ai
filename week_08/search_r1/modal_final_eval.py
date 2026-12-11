from pathlib import Path

import modal


SOURCE_DIR = Path(__file__).parent

REQUIREMENTS = (
    SOURCE_DIR.parent
    / "tiny-zero-lora"
    / "requirements.txt"
)

app = modal.App("week08-search-r1-final-eval")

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








evaluation_image = (
    agent_image
    .add_local_file(
        SOURCE_DIR / "evaluation_rollout.py",
        "/app/evaluation_rollout.py",
    )
    .add_local_file(
        SOURCE_DIR / "evaluate_trained.py",
        "/app/evaluate_trained.py",
    )
)


@app.function(
    image=evaluation_image,
    gpu="A100",
    cpu=4,
    memory=16384,
    timeout=2700,
    volumes={
        "/data": model_volume,
    },
)
def evaluate(
    method: str = "base",
    limit: int = 0,
    batch_size: int = 8,
):
    from evaluate_trained import evaluate as run_eval

    retriever = RetrieverService()

    result = run_eval(
        retriever=retriever,
        method=method,
        limit=limit,
        batch_size=batch_size,
    )

    model_volume.commit()

    return result
