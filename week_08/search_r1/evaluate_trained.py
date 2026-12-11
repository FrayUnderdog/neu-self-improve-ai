import json
import time

from pathlib import Path
from collections import Counter
from types import SimpleNamespace

import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from peft import PeftModel

from dataset import load_bamboogle
from metrics import exact_match
from search_agent import build_prompt

from evaluation_rollout import (
    make_rollout_func,
    MAX_SEARCHES,
    MAX_RESPONSE_TOKENS,
    MAX_OBS_TOKENS,
)


MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

TRAINED_DIR = Path("/data/search_r1/trained")

ADAPTERS = {
    "base": None,
    "grpo": TRAINED_DIR / "grpo-train-100",
    "ppo": TRAINED_DIR / "ppo-train-100",
}


def evaluate(
    retriever,
    method="base",
    limit=0,
    batch_size=8,
):
    assert method in ADAPTERS
    assert limit >= 0
    assert batch_size > 0

    torch.manual_seed(42)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        padding_side="left",
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda")

    adapter_path = ADAPTERS[method]

    if adapter_path is not None:
        assert (
            adapter_path / "adapter_config.json"
        ).is_file()

        assert (
            adapter_path / "adapter_model.safetensors"
        ).is_file()

        model = PeftModel.from_pretrained(
            model,
            str(adapter_path),
            is_trainable=False,
        )

        print("Adapter loaded:", adapter_path)

    model.eval()

    records = load_bamboogle()

    assert len(records) == 125

    if limit > 0:
        records = records[:limit]

    print("Method:", method)
    print("Questions:", len(records))

    rollout_func = make_rollout_func(retriever)

    context = SimpleNamespace(
        processing_class=tokenizer,
        model=model,
        num_generations=1,
        accelerator=SimpleNamespace(
            unwrap_model=lambda model: model
        ),
        state=SimpleNamespace(global_step=0),
    )

    predictions = []

    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    for offset in range(
        0, len(records), batch_size
    ):
        batch = records[
            offset:offset + batch_size
        ]

        prompts = [
            build_prompt(
                tokenizer, row["question"]
            )
            for row in batch
        ]

        context.state.global_step = (
            offset // batch_size
        )

        with torch.inference_mode():
            rollout = rollout_func(
                prompts, context
            )

        for i, row in enumerate(batch):
            answer = rollout["final_answer"][i]

            correct = (
                int(exact_match(
                    answer, row["answers"]
                ))
                if answer else 0
            )

            completion_ids = (
                rollout["completion_ids"][i]
            )

            env_mask = rollout["env_mask"][i]

            predictions.append({
                "id": row["id"],
                "question": row["question"],
                "answers": row["answers"],
                "prediction": answer,
                "exact_match": correct,
                "status": (
                    "answered"
                    if answer
                    else "invalid_or_incomplete"
                ),
                "search_count": (
                    rollout["search_count"][i]
                ),
                "model_tokens": sum(env_mask),
                "environment_tokens": (
                    env_mask.count(0)
                ),
                "completion": tokenizer.decode(
                    completion_ids,
                    skip_special_tokens=True,
                ),
            })

        print(
            f"Progress: {len(predictions)}/{len(records)}"
            f" | Correct: {sum(r['exact_match'] for r in predictions)}",
            flush=True,
        )

    elapsed = time.perf_counter() - start

    total = len(predictions)

    correct = sum(
        r["exact_match"] for r in predictions
    )

    answered = sum(
        r["status"] == "answered"
        for r in predictions
    )

    searches = sum(
        r["search_count"] for r in predictions
    )

    summary = {
        "method": method,
        "model": MODEL_ID,
        "adapter": (
            str(adapter_path)
            if adapter_path is not None
            else None
        ),
        "dataset": "Bamboogle",
        "total": total,
        "correct": correct,
        "exact_match": correct / total,
        "answered": answered,
        "answer_rate": answered / total,
        "search_calls": searches,
        "average_searches": searches / total,
        "average_model_tokens": sum(
            r["model_tokens"]
            for r in predictions
        ) / total,
        "average_environment_tokens": sum(
            r["environment_tokens"]
            for r in predictions
        ) / total,
        "status_distribution": dict(Counter(
            r["status"] for r in predictions
        )),
        "elapsed_seconds": elapsed,
        "max_searches": MAX_SEARCHES,
        "max_response_tokens": MAX_RESPONSE_TOKENS,
        "max_observation_tokens": MAX_OBS_TOKENS,
        "retrieval_top_k": 3,
        "batch_size": batch_size,
        "do_sample": False,
        "peak_gpu_memory_gib": (
            torch.cuda.max_memory_allocated()
            / 1024**3
        ),
    }

    suffix = (
        "full" if limit == 0
        else f"sample-{limit}"
    )

    output_dir = Path(
        f"/data/search_r1/final-eval/{method}-{suffix}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    with (
        output_dir / "predictions.jsonl"
    ).open("w", encoding="utf-8") as f:
        for row in predictions:
            f.write(
                json.dumps(row, ensure_ascii=False)
                + "\n"
            )

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\n=== Final Evaluation Summary ===")
    print(json.dumps(summary, indent=2))

    return summary
