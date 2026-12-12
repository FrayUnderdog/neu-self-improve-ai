import json
import time
from pathlib import Path

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)

from dataset import load_bamboogle
from metrics import exact_match
from agent import AgentFlow, QwenGenerator
from tools import wikipedia_search


MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"


def evaluate(
    limit=5,
    max_turns=3,
    adapter_path=None,
    checkpoint_commit=None,
    model_revision=None,
    dataset_revision=None,
):
    assert limit >= 0
    assert max_turns > 0

    torch.manual_seed(42)

    records = load_bamboogle(revision=dataset_revision)

    if limit > 0:
        records = records[:limit]

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=model_revision,
        padding_side="left",
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=model_revision,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda")

    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model,
            adapter_path,
            is_trainable=False,
        )

    model.eval()

    agent = AgentFlow(
        generate=QwenGenerator(model, tokenizer),
        search=wikipedia_search,
        max_turns=max_turns,
    )

    method = (
        "agentflow-grpo"
        if adapter_path
        else "agentflow-base"
    )

    suffix = (
        "full" if limit == 0
        else f"sample-{limit}"
    )

    output_dir = Path(
        f"/results/part1/{method}-{suffix}"
    )

    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    results = []
    start = time.perf_counter()

    torch.cuda.reset_peak_memory_stats()

    with (
        output_dir / "predictions.jsonl"
    ).open("w", encoding="utf-8") as f:

        for index, row in enumerate(records, 1):

            result = agent.solve(
                row["question"],
                sample=False,
            )

            answer = result["answer"]

            score = exact_match(
                answer,
                row["answers"],
            )

            record = {
                **row,
                "prediction": answer,
                "exact_match": score,
                "turns": result["turns"],
                "search_count": result["search_count"],
                "trace": result["trace"],
            }

            results.append(record)

            f.write(
                json.dumps(
                    record, ensure_ascii=False
                ) + "\n"
            )

            f.flush()

            correct = sum(
                r["exact_match"]
                for r in results
            )

            elapsed = time.perf_counter() - start

            eta = (
                elapsed / index
                * (len(records) - index)
            )

            print(
                f"[{index}/{len(records)}]"
                f" Correct={correct}"
                f" Turns={result['turns']}"
                f" Searches={result['search_count']}"
                f" ETA={eta / 60:.1f}min",
                flush=True,
            )

            if limit > 0:
                print(json.dumps(
                    record,
                    ensure_ascii=False,
                    indent=2,
                ))

            if (
                checkpoint_commit
                and index % 10 == 0
            ):
                checkpoint_commit()

    total = len(results)
    correct = sum(r["exact_match"] for r in results)

    summary = {
        "method": method,
        "model": MODEL_ID,
        "dataset_revision": dataset_revision,
        "model_revision": model_revision or getattr(
            model.config, "_commit_hash", None
        ),
        "adapter": adapter_path,
        "dataset": "Bamboogle",
        "metric": "normalized_exact_match",
        "total": total,
        "correct": correct,
        "exact_match": correct / total,
        "max_turns": max_turns,
        "average_turns": sum(
            r["turns"] for r in results
        ) / total,
        "average_searches": sum(
            r["search_count"] for r in results
        ) / total,
        "invalid_plans": sum(
            turn["tool"] is None
            for r in results
            for turn in r["trace"]
        ),
        "elapsed_seconds": (
            time.perf_counter() - start
        ),
        "peak_gpu_memory_gib": (
            torch.cuda.max_memory_allocated()
            / 1024**3
        ),
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n=== AgentFlow Summary ===")
    print(json.dumps(summary, indent=2))

    return summary
