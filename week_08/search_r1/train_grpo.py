import json
import time
from pathlib import Path

import torch

from datasets import Dataset
from transformers import AutoTokenizer, TrainerCallback
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

from metrics import exact_match
from search_agent import build_prompt

from training_rollout import (
    make_rollout_func,
    MAX_COMPLETION_TOKENS,
)


MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

DATA_DIR = Path(
    "/data/search_r1/training-data"
)


def load_training_dataset(tokenizer):
    rows = [
        json.loads(line)
        for line in (
            DATA_DIR / "train.jsonl"
        ).read_text().splitlines()
        if line.strip()
    ]

    records = []

    for row in rows:
        records.append({
            "prompt": build_prompt(
                tokenizer,
                row["question"],
            ),
            "answers": row["answers"],
        })

    return Dataset.from_list(records)


def em_reward(
    completions,
    answers,
    final_answer,
    **kwargs,
):
    rewards = [
        float(exact_match(prediction, gold))
        if prediction else 0.0
        for prediction, gold in zip(
            final_answer, answers, strict=True
        )
    ]

    print(
        "REWARD"
        f" | correct={sum(rewards):.0f}/{len(rewards)}"
        f" | mean={sum(rewards) / len(rewards):.4f}",
        flush=True,
    )

    return rewards


def train(
    retriever,
    steps=5,
    run_name="grpo-smoke-5",
    checkpoint_commit=None,
):
    output_dir = Path(
        f"/data/search_r1/trained/{run_name}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        padding_side="left",
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = load_training_dataset(tokenizer)

    print("Training samples:", len(dataset))
    print("Training steps:", steps)
    print("Output directory:", output_dir)

    config = GRPOConfig(
        output_dir=str(output_dir),

        model_init_kwargs={
            "dtype": "bfloat16",
            "attn_implementation": "sdpa",
        },

        learning_rate=2e-5,
        weight_decay=0.0,
        max_steps=steps,
        lr_scheduler_type="linear",

        per_device_train_batch_size=8,
        gradient_accumulation_steps=1,

        num_generations=4,
        num_iterations=1,

        max_completion_length=MAX_COMPLETION_TOKENS,

        temperature=1.0,
        top_p=1.0,
        top_k=0,

        use_vllm=False,

        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },

        beta=0.001,
        loss_type="grpo",

        mask_truncated_completions=False,

        logging_steps=1,
        eval_strategy="no",
        save_strategy="steps",
        save_steps=20,
        save_total_limit=2,

        report_to="none",
        disable_tqdm=True,
        seed=42,
    )

    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        task_type="CAUSAL_LM",
    )

    trainer = GRPOTrainer(
        model=MODEL_ID,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        reward_funcs=em_reward,
        peft_config=lora,
        rollout_func=make_rollout_func(
            retriever
        ),
    )

    trainer.model.print_trainable_parameters()

    # Capture initial LoRA B parameters so we can
    # verify that actual optimization occurred.
    before = {
        name: p.detach().cpu().clone()
        for name, p in trainer.model.named_parameters()
        if p.requires_grad and "lora_B" in name
    }

    assert before, "No trainable LoRA parameters found"

    start = time.perf_counter()

    if checkpoint_commit is not None:
        class CommitCheckpoint(TrainerCallback):
            def on_save(self, args, state, control, **kwargs):
                if state.is_world_process_zero:
                    checkpoint_commit()
                    print(
                        f"CHECKPOINT COMMITTED | step={state.global_step}",
                        flush=True,
                    )
                return control

        trainer.add_callback(CommitCheckpoint())

    trainer.train()

    elapsed = time.perf_counter() - start

    assert trainer.state.global_step == steps

    max_change = 0.0

    for name, parameter in (
        trainer.model.named_parameters()
    ):
        if name not in before:
            continue

        after = parameter.detach().cpu()

        assert torch.isfinite(after).all()

        difference = (
            after - before[name]
        ).abs().max().item()

        max_change = max(
            max_change, difference
        )

    print("Maximum LoRA parameter change:", max_change)

    trainer.save_model(str(output_dir))
    trainer.save_state()

    tokenizer.save_pretrained(output_dir)

    summary = {
        "algorithm": "grpo",
        "base_model": MODEL_ID,
        "peft": "lora",
        "lora_rank": 16,
        "steps": trainer.state.global_step,
        "train_samples": len(dataset),
        "batch_size": 8,
        "num_generations": 4,
        "elapsed_seconds": elapsed,
        "average_step_seconds": elapsed / steps,
        "max_lora_parameter_change": max_change,
        "parameters_updated": max_change > 0,
        "peak_gpu_memory_gib": (
            torch.cuda.max_memory_allocated()
            / 1024**3
        ),
        "log_history": trainer.state.log_history,
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\n=== Training Summary ===")
    print(json.dumps(summary, indent=2))

    return summary
