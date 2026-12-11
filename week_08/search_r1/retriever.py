import json
import time
from array import array
from pathlib import Path

import faiss
import numpy as np
import torch
import torch.nn.functional as F

from transformers import AutoModel, AutoTokenizer


ROOT = Path("/retrieval")

INDEX_PATH = ROOT / "e5_Flat.index"
CORPUS_PATH = ROOT / "wiki-18.jsonl"
OFFSETS_PATH = ROOT / "offsets.npy"

MODEL_ID = "intfloat/e5-base-v2"


def build_offsets(expected_count):
    if OFFSETS_PATH.exists():
        offsets = np.load(
            OFFSETS_PATH,
            allow_pickle=False,
        )

        if len(offsets) == expected_count:
            print("Reusing existing corpus offsets.")
            return offsets

    print("Building corpus offset index...", flush=True)

    start = time.perf_counter()

    positions = array("Q")
    position = 0

    with CORPUS_PATH.open("rb") as f:
        for line in f:
            positions.append(position)
            position += len(line)

            if len(positions) % 5_000_000 == 0:
                print(
                    "Indexed passages:",
                    len(positions),
                    flush=True,
                )

    offsets = np.asarray(
        positions,
        dtype=np.uint64,
    )

    assert len(offsets) == expected_count, (
        f"Corpus rows: {len(offsets)}, "
        f"FAISS vectors: {expected_count}"
    )

    assert position == CORPUS_PATH.stat().st_size

    temp = ROOT / "offsets.tmp.npy"

    np.save(temp, offsets)
    temp.replace(OFFSETS_PATH)

    print("Corpus passages:", len(offsets))
    print("Offset index bytes:", OFFSETS_PATH.stat().st_size)
    print(
        "Offset build seconds:",
        round(time.perf_counter() - start, 2),
    )

    return offsets


class DenseRetriever:

    def __init__(self):
        torch.set_num_threads(8)
        faiss.omp_set_num_threads(8)

        print("Loading FAISS index...", flush=True)

        start = time.perf_counter()

        self.index = faiss.read_index(
            str(INDEX_PATH)
        )

        print("Index type:", type(self.index).__name__)
        print("Index vectors:", self.index.ntotal)
        print("Vector dimension:", self.index.d)
        print("Metric type:", self.index.metric_type)
        print(
            "Index load seconds:",
            round(time.perf_counter() - start, 2),
        )

        assert self.index.d == 768
        assert self.index.is_trained
        assert self.index.ntotal > 0

        self.offsets = build_offsets(
            self.index.ntotal
        )

        assert len(self.offsets) == self.index.ntotal

        print("Index/corpus count check passed.")

        print("Loading E5 encoder...", flush=True)

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID
        )

        self.model = AutoModel.from_pretrained(
            MODEL_ID,
            dtype=torch.float32,
        )

        self.model.eval()

        print("Retriever ready.", flush=True)

    @torch.inference_mode()
    def encode(self, queries):
        texts = [
            "query: " + query
            for query in queries
        ]

        inputs = self.tokenizer(
            texts,
            max_length=256,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )

        outputs = self.model(**inputs)

        hidden = outputs.last_hidden_state

        mask = inputs["attention_mask"].unsqueeze(-1)

        # Mean pooling over non-padding tokens.
        embeddings = (
            (hidden * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1)
        )

        embeddings = F.normalize(
            embeddings,
            p=2,
            dim=1,
        )

        return np.ascontiguousarray(
            embeddings.cpu().numpy(),
            dtype=np.float32,
        )

    def batch_search(self, queries, top_k=3):
        if not queries:
            return []

        embeddings = self.encode(queries)

        scores, indices = self.index.search(
            embeddings,
            top_k,
        )

        results = []

        with CORPUS_PATH.open("rb") as f:
            for row_scores, row_indices in zip(
                scores, indices
            ):
                documents = []

                for score, idx in zip(
                    row_scores, row_indices
                ):
                    idx = int(idx)

                    if idx < 0:
                        continue

                    f.seek(int(self.offsets[idx]))

                    document = json.loads(
                        f.readline()
                    )

                    documents.append({
                        "document": document,
                        "score": float(score),
                        "index": idx,
                    })

                results.append(documents)

        return results

    def search(self, query, top_k=3):
        return self.batch_search(
            [query],
            top_k=top_k,
        )[0]
