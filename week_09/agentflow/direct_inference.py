import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from dataset import load_bamboogle
from metrics import exact_match


MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
MAX_NEW_TOKENS = 64
SEED = 42


def build_prompt(tokenizer, question):
    messages = [
        {
            "role": "user",
            "content": (
                "Answer the following question "
                "with a short answer only.\n\n"
                f"Question: {question}"
            ),
        }
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def evaluate(limit=0, batch_size=4):
    assert limit >= 0
    assert batch_size > 0

    torch.manual_seed(SEED)

    records = load_bamboogle()

    if limit > 0:
        records = records[:limit]

    print("Model:", MODEL_ID)
    print("Questions:", len(records))
    print("Batch size:", batch_size)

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

    model.eval()

    torch.cuda.reset_peak_memory_stats()

    results = []
    start = time.perf_counter()

    with torch.inference_mode():

        for offset in range(0, len(records), batch_size):

            batch = records[offset:offset + batch_size]

            prompts = [
                build_prompt(tokenizer, row["question"])
                for row in batch
            ]

            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
            ).to("cuda")

            generated = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

            # Remove input tokens from generated sequences.
            new_tokens = generated[
                :, inputs["input_ids"].shape[1]:
            ]

            predictions = tokenizer.batch_decode(
                new_tokens,
                skip_special_tokens=True,
            )

            for row, prediction in zip(
                batch, predictions, strict=True
            ):
                prediction = prediction.strip()

                score = exact_match(
                    prediction,
                    row["answers"],
                )

                results.append({
                    **row,
                    "prediction": prediction,
                    "exact_match": score,
                })

            correct = sum(
                row["exact_match"] for row in results
            )

            print(
                f"Progress: {len(results)}/{len(records)}"
                f" | Correct: {correct}",
                flush=True,
            )

    elapsed = time.perf_counter() - start
    correct = sum(row["exact_match"] for row in results)

    summary = {
        "method": "direct_inference",
        "model": MODEL_ID,
        "model_revision": getattr(
            model.config, "_commit_hash", None
        ),
        "dataset": "Bamboogle",
        "metric": "normalized_exact_match",
        "total": len(results),
        "correct": correct,
        "exact_match": correct / len(results),
        "elapsed_seconds": elapsed,
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "batch_size": batch_size,
        "seed": SEED,
        "peak_gpu_memory_gib": (
            torch.cuda.max_memory_allocated() / 1024**3
        ),
    }

    suffix = "full" if limit == 0 else f"sample-{limit}"

    output_dir = Path(
        f"/results/part1/direct-{suffix}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "predictions.jsonl").open(
        "w", encoding="utf-8"
    ) as f:
        for row in results:
            f.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n=== Direct Inference Summary ===")
    print(json.dumps(summary, indent=2))

    if limit > 0:
        for row in results[:5]:
            print("\nQuestion:", row["question"])
            print("Prediction:", row["prediction"])
            print("Ground Truth:", row["answers"])
            print("Exact Match:", row["exact_match"])

    return summary
