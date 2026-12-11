from pathlib import Path

import modal


SOURCE_DIR = Path(__file__).parent

REQUIREMENTS = (
    SOURCE_DIR.parent
    / "tiny-zero-lora"
    / "requirements.txt"
)

app = modal.App("week08-search-r1-retriever")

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


@app.function(
    image=image,
    cpu=8,
    memory=(98304, 114688),
    timeout=1800,
    volumes={
        "/retrieval": retrieval_volume,
        "/data": model_volume,
    },
)
def smoke():
    import json
    import time
    from pathlib import Path

    from retriever import DenseRetriever

    retriever = DenseRetriever()

    # Persist the byte offset index and E5 cache.
    retrieval_volume.commit()
    model_volume.commit()

    queries = [
        "Albert Einstein birthplace",
        "Eiffel Tower location",
        "Who wrote The Lord of the Rings?",
    ]

    start = time.perf_counter()

    results = retriever.batch_search(
        queries,
        top_k=3,
    )

    elapsed = time.perf_counter() - start

    assert len(results) == len(queries)

    records = []

    for query, documents in zip(queries, results):
        assert len(documents) == 3

        print("\n" + "=" * 60)
        print("Query:", query)

        for rank, hit in enumerate(documents, 1):
            document = hit["document"]

            assert "id" in document
            assert "contents" in document

            print(
                f"\nRank {rank}"
                f" | Score: {hit['score']:.4f}"
                f" | Index: {hit['index']}"
            )

            print(document["contents"][:400])

        records.append({
            "query": query,
            "documents": documents,
        })

    summary = {
        "index_type": type(retriever.index).__name__,
        "index_vectors": int(retriever.index.ntotal),
        "corpus_passages": len(retriever.offsets),
        "vector_dimension": int(retriever.index.d),
        "metric_type": int(retriever.index.metric_type),
        "device": "cpu",
        "encoder_dtype": "float32",
        "queries": len(queries),
        "top_k": 3,
        "batch_search_seconds": elapsed,
    }

    output_dir = Path(
        "/data/search_r1/retriever-smoke"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    (output_dir / "results.json").write_text(
        json.dumps(
            records,
            indent=2,
            ensure_ascii=False,
        )
    )

    model_volume.commit()

    print("\n=== Retriever Summary ===")
    print(json.dumps(summary, indent=2))
    print("Retriever smoke test passed.")

    return summary
