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


MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"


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


def evaluate(limit=0, batch_size=8):
    dataset = load_bamboogle()

    if limit > 0:
        dataset = dataset[:limit]

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        padding_side="left",
    )

    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
    ).to("cuda")

    model.eval()

    results = []
    start = time.perf_counter()

    with torch.inference_mode():
        for offset in range(
            0, len(dataset), batch_size
        ):
            batch = dataset[
                offset:offset + batch_size
            ]

            prompts = [
                build_prompt(
                    tokenizer,
                    row["question"]
                )
                for row in batch
            ]

            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
            ).to("cuda")

            generated = model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

            new_tokens = generated[
                :, inputs["input_ids"].shape[1]:
            ]

            predictions = tokenizer.batch_decode(
                new_tokens,
                skip_special_tokens=True,
            )

            for row, prediction in zip(
                batch, predictions
            ):
                prediction = prediction.strip()

                score = exact_match(
                    prediction,
                    row["answers"]
                )

                results.append({
                    **row,
                    "prediction": prediction,
                    "exact_match": score,
                })

            correct = sum(
                row["exact_match"]
                for row in results
            )

            print(
                f"Progress: {len(results)}/{len(dataset)}"
                f" | Correct: {correct}",
                flush=True,
            )

    elapsed = time.perf_counter() - start

    correct = sum(
        row["exact_match"]
        for row in results
    )

    summary = {
        "method": "direct_inference",
        "model": MODEL_ID,
        "dataset": "Bamboogle",
        "total": len(results),
        "correct": correct,
        "exact_match": correct / len(results),
        "elapsed_seconds": elapsed,
        "max_new_tokens": 64,
        "do_sample": False,
        "batch_size": batch_size,
    }

    suffix = "full" if limit == 0 else f"sample-{limit}"

    output_dir = Path(
        f"/data/search_r1/direct-{suffix}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    with (output_dir / "predictions.jsonl").open(
        "w", encoding="utf-8"
    ) as f:
        for row in results:
            f.write(json.dumps(
                row, ensure_ascii=False
            ) + "\n")

    with (output_dir / "summary.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))

    return summary
