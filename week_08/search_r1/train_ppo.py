import json
import random
import time

from pathlib import Path
from types import SimpleNamespace
from statistics import mean

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, PeftModel

from metrics import exact_match
from search_agent import build_prompt
from training_rollout import make_rollout_func


MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

DATA_DIR = Path("/data/search_r1/training-data")

BATCH_SIZE = 8
GROUP_SIZE = 4
MINI_BATCH_SIZE = 2
PPO_EPOCHS = 2

ACTOR_LR = 2e-5
CRITIC_LR = 1e-4

GAMMA = 1.0
GAE_LAMBDA = 0.95
CLIP_EPS = 0.2
VALUE_COEF = 0.5
KL_COEF = 0.001


def load_rows():
    return [
        json.loads(line)
        for line in (
            DATA_DIR / "train.jsonl"
        ).read_text().splitlines()
        if line.strip()
    ]


def score_actions(
    policy,
    critic,
    tokenizer,
    trajectories,
    need_values=True,
):
    """
    Compute log probabilities and state values only
    at model-generated action token positions.
    """

    sequences = [
        row["prompt_ids"] + row["completion_ids"]
        for row in trajectories
    ]

    width = max(map(len, sequences))

    input_ids = torch.tensor([
        ids + [tokenizer.pad_token_id] * (
            width - len(ids)
        )
        for ids in sequences
    ], dtype=torch.long, device="cuda")

    attention_mask = torch.tensor([
        [1] * len(ids) + [0] * (
            width - len(ids)
        )
        for ids in sequences
    ], dtype=torch.long, device="cuda")

    outputs = policy(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=need_values,
        use_cache=False,
        return_dict=True,
    )

    results = []

    for i, row in enumerate(trajectories):
        prompt_length = len(row["prompt_ids"])

        # Environment tokens remain in the sequence,
        # but are excluded from the PPO objective.
        action_positions = torch.tensor([
            prompt_length + j
            for j, mask in enumerate(row["env_mask"])
            if mask == 1
        ], dtype=torch.long, device="cuda")

        assert len(action_positions) > 0

        # Token t is predicted by the logits at t-1.
        prediction_positions = action_positions - 1

        logits = outputs.logits[
            i, prediction_positions
        ].float()

        targets = input_ids[i, action_positions]

        logprobs = -F.cross_entropy(
            logits,
            targets,
            reduction="none",
        )

        values = None

        if need_values:
            hidden = outputs.hidden_states[-1][
                i, prediction_positions
            ]

            values = critic(
                hidden.float()
            ).squeeze(-1)

        results.append((logprobs, values))

    return results


def compute_gae(rewards, values):
    """
    GAE over the model's action tokens.
    Retrieved information does not count as an action.
    """

    rewards_cpu = rewards.detach().cpu()
    values_cpu = values.detach().cpu()

    advantages = torch.zeros_like(values_cpu)

    gae = 0.0
    next_value = 0.0

    for t in reversed(range(len(rewards_cpu))):
        delta = (
            float(rewards_cpu[t])
            + GAMMA * next_value
            - float(values_cpu[t])
        )

        gae = delta + (
            GAMMA * GAE_LAMBDA * gae
        )

        advantages[t] = gae
        next_value = float(values_cpu[t])

    returns = advantages + values_cpu

    return (
        advantages.to(values.device),
        returns.to(values.device),
    )


def max_parameter_change(before, model):
    changes = []

    for name, parameter in model.named_parameters():
        if name in before:
            after = parameter.detach().cpu()

            assert torch.isfinite(after).all()

            changes.append(
                (after - before[name]).abs().max().item()
            )

    assert changes
    return max(changes)


def train(
    retriever,
    steps=3,
    run_name="ppo-smoke-3",
    checkpoint_commit=None,
    resume_step=0,
):
    torch.manual_seed(42)
    rng = random.Random(42)

    rows = load_rows()
    rng.shuffle(rows)

    assert steps * 2 <= len(rows)

    output_dir = Path(
        f"/data/search_r1/trained/{run_name}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    assert 0 <= resume_step < steps

    resume_dir = None

    if resume_step > 0:
        resume_dir = output_dir / f"checkpoint-{resume_step}"

        for filename in [
            "adapter_config.json",
            "adapter_model.safetensors",
            "value_head.pt",
            "training_state.pt",
        ]:
            assert (resume_dir / filename).is_file(), (
                f"Missing checkpoint file: {filename}"
            )

        print("Resuming from:", resume_dir, flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        padding_side="left",
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda")

    if resume_dir is not None:
        policy = PeftModel.from_pretrained(
            base_model,
            str(resume_dir),
            is_trainable=True,
        )
    else:
        policy = get_peft_model(
            base_model,
            LoraConfig(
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
            ),
        )

    # Disable dropout during rollout and scoring.
    # eval() does not disable gradient computation.
    policy.eval()

    critic = nn.Linear(
        policy.config.hidden_size,
        1,
        dtype=torch.float32,
    ).to("cuda")

    nn.init.zeros_(critic.weight)
    nn.init.zeros_(critic.bias)

    policy.print_trainable_parameters()

    actor_parameters = [
        p for p in policy.parameters()
        if p.requires_grad
    ]

    critic_parameters = list(critic.parameters())

    trainable_parameters = (
        actor_parameters + critic_parameters
    )

    optimizer = torch.optim.AdamW([
        {
            "params": actor_parameters,
            "lr": ACTOR_LR,
        },
        {
            "params": critic_parameters,
            "lr": CRITIC_LR,
        },
    ], weight_decay=0.0)

    checkpoint_state = None

    if resume_dir is not None:
        critic.load_state_dict(
            torch.load(
                resume_dir / "value_head.pt",
                map_location="cpu",
                weights_only=True,
            )
        )

        checkpoint_state = torch.load(
            resume_dir / "training_state.pt",
            map_location="cpu",
            weights_only=True,
        )

        optimizer.load_state_dict(
            checkpoint_state["optimizer"]
        )

        assert checkpoint_state["step"] == resume_step

        print("Actor, Critic and Optimizer restored.")

    actor_before = {
        name: p.detach().cpu().clone()
        for name, p in policy.named_parameters()
        if p.requires_grad and "lora_B" in name
    }

    critic_before = {
        name: p.detach().cpu().clone()
        for name, p in critic.named_parameters()
    }

    assert actor_before

    rollout_func = make_rollout_func(retriever)

    # Small compatibility wrapper for the previously
    # tested rollout function. No TRL trainer is used.
    context = SimpleNamespace(
        processing_class=tokenizer,
        model=policy,
        num_generations=GROUP_SIZE,
        accelerator=SimpleNamespace(
            unwrap_model=lambda model: model
        ),
        state=SimpleNamespace(global_step=0),
    )

    history = []
    optimizer_updates = 0
    previous_elapsed = 0.0

    if checkpoint_state is not None:
        history = checkpoint_state["history"]

        assert len(history) == resume_step

        optimizer_updates = history[-1]["optimizer_updates"]

        previous_elapsed = sum(
            row["step_time"] for row in history
        )

        # Restore the Python shuffle state where available.
        if "python_rng_state" in checkpoint_state:
            rng.setstate(
                checkpoint_state["python_rng_state"]
            )
        else:
            for _ in range(resume_step * PPO_EPOCHS):
                order = list(range(BATCH_SIZE))
                rng.shuffle(order)

        # Older checkpoints did not save Torch RNG states.
        if "torch_rng_state" in checkpoint_state:
            torch.set_rng_state(
                checkpoint_state["torch_rng_state"]
            )
            torch.cuda.set_rng_state(
                checkpoint_state["cuda_rng_state"]
            )
        else:
            torch.manual_seed(42 + resume_step)

        print(
            f"RESUME | completed_rounds={resume_step}"
            f" | optimizer_updates={optimizer_updates}",
            flush=True,
        )

    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    for step in range(resume_step, steps):
        step_start = time.perf_counter()

        context.state.global_step = step

        selected = rows[step * 2:step * 2 + 2]

        batch = [
            row
            for row in selected
            for _ in range(GROUP_SIZE)
        ]

        assert len(batch) == BATCH_SIZE

        prompts = [
            build_prompt(tokenizer, row["question"])
            for row in batch
        ]

        # 1. Collect on-policy trajectories.
        rollout = rollout_func(prompts, context)

        trajectories = []

        for i, row in enumerate(batch):
            answer = rollout["final_answer"][i]

            reward = (
                float(exact_match(
                    answer, row["answers"]
                ))
                if answer else 0.0
            )

            trajectory = {
                "prompt_ids": rollout["prompt_ids"][i],
                "completion_ids": rollout["completion_ids"][i],
                "env_mask": rollout["env_mask"][i],
                "reward": reward,
            }

            assert len(
                trajectory["completion_ids"]
            ) == len(trajectory["env_mask"])

            trajectories.append(trajectory)

        # 2. Freeze old-policy scores and compute
        #    reference-model KL rewards.
        with torch.no_grad():
            for offset in range(
                0, BATCH_SIZE, MINI_BATCH_SIZE
            ):
                chunk = trajectories[
                    offset:offset + MINI_BATCH_SIZE
                ]

                old_scores = score_actions(
                    policy, critic, tokenizer, chunk
                )

                # The frozen base model serves as
                # the reference policy.
                with policy.disable_adapter():
                    reference_scores = score_actions(
                        policy,
                        critic,
                        tokenizer,
                        chunk,
                        need_values=False,
                    )

                for row, old, reference in zip(
                    chunk, old_scores, reference_scores
                ):
                    old_logp, old_values = old
                    reference_logp, _ = reference

                    sampled_kl = (
                        old_logp - reference_logp
                    )

                    rewards = -KL_COEF * sampled_kl

                    # Terminal task reward.
                    rewards[-1] += row["reward"]

                    advantages, returns = compute_gae(
                        rewards, old_values
                    )

                    row.update({
                        "old_logp": old_logp.detach(),
                        "old_values": old_values.detach(),
                        "advantages": advantages,
                        "returns": returns,
                        "sampled_kl": sampled_kl.mean().item(),
                    })

        # Normalize advantages across action tokens,
        # not within question groups as in GRPO.
        all_advantages = torch.cat([
            row["advantages"]
            for row in trajectories
        ])

        adv_mean = all_advantages.mean()

        adv_std = all_advantages.std(
            unbiased=False
        ).clamp(min=1e-8)

        for row in trajectories:
            row["advantages"] = (
                row["advantages"] - adv_mean
            ) / adv_std

        actor_losses = []
        value_losses = []
        clip_fractions = []
        update_kls = []
        gradient_norms = []

        # 3. Optimize actor and critic using PPO.
        for epoch in range(PPO_EPOCHS):
            order = list(range(BATCH_SIZE))
            rng.shuffle(order)

            for offset in range(
                0, BATCH_SIZE, MINI_BATCH_SIZE
            ):
                chunk = [
                    trajectories[i]
                    for i in order[
                        offset:offset + MINI_BATCH_SIZE
                    ]
                ]

                scores = score_actions(
                    policy, critic, tokenizer, chunk
                )

                new_logp = torch.cat([
                    logp for logp, _ in scores
                ])

                new_values = torch.cat([
                    values for _, values in scores
                ])

                old_logp = torch.cat([
                    row["old_logp"] for row in chunk
                ])

                old_values = torch.cat([
                    row["old_values"] for row in chunk
                ])

                advantages = torch.cat([
                    row["advantages"] for row in chunk
                ])

                returns = torch.cat([
                    row["returns"] for row in chunk
                ])

                log_ratio = (
                    new_logp - old_logp
                ).clamp(-20, 20)

                ratio = log_ratio.exp()

                objective = ratio * advantages

                clipped_objective = ratio.clamp(
                    1.0 - CLIP_EPS,
                    1.0 + CLIP_EPS,
                ) * advantages

                actor_loss = -torch.minimum(
                    objective,
                    clipped_objective,
                ).mean()

                clipped_values = old_values + (
                    new_values - old_values
                ).clamp(-CLIP_EPS, CLIP_EPS)

                value_loss = 0.5 * torch.maximum(
                    (new_values - returns).square(),
                    (clipped_values - returns).square(),
                ).mean()

                loss = (
                    actor_loss
                    + VALUE_COEF * value_loss
                )

                assert torch.isfinite(loss)

                optimizer.zero_grad(set_to_none=True)

                loss.backward()

                grad_norm = (
                    torch.nn.utils.clip_grad_norm_(
                        trainable_parameters,
                        max_norm=1.0,
                        error_if_nonfinite=True,
                    )
                )

                optimizer.step()

                optimizer_updates += 1

                actor_losses.append(
                    actor_loss.item()
                )

                value_losses.append(
                    value_loss.item()
                )

                gradient_norms.append(
                    grad_norm.item()
                )

                with torch.no_grad():
                    clip_fractions.append(
                        (
                            (ratio - 1).abs() > CLIP_EPS
                        ).float().mean().item()
                    )

                    update_kls.append(
                        (
                            ratio - 1 - log_ratio
                        ).mean().item()
                    )

        elapsed = time.perf_counter() - step_start

        metrics = {
            "step": step + 1,
            "reward": mean(
                r["reward"] for r in trajectories
            ),
            "actor_loss": mean(actor_losses),
            "value_loss": mean(value_losses),
            "grad_norm": mean(gradient_norms),
            "clip_fraction": mean(clip_fractions),
            "update_approx_kl": mean(update_kls),
            "reference_sampled_kl": mean(
                r["sampled_kl"] for r in trajectories
            ),
            "search_calls": sum(
                rollout["search_count"]
            ),
            "answer_rate": mean(
                bool(answer)
                for answer in rollout["final_answer"]
            ),
            "model_tokens": sum(
                sum(r["env_mask"])
                for r in trajectories
            ),
            "environment_tokens": sum(
                r["env_mask"].count(0)
                for r in trajectories
            ),
            "optimizer_updates": optimizer_updates,
            "step_time": elapsed,
        }

        history.append(metrics)

        print(
            "PPO " + json.dumps(metrics),
            flush=True,
        )

        if (step + 1) % 20 == 0:
            checkpoint = (
                output_dir / f"checkpoint-{step + 1}"
            )

            checkpoint.mkdir(
                parents=True, exist_ok=True
            )

            policy.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)

            torch.save(
                critic.state_dict(),
                checkpoint / "value_head.pt",
            )

            torch.save({
                "optimizer": optimizer.state_dict(),
                "step": step + 1,
                "history": history,
                "python_rng_state": rng.getstate(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state(),
            }, checkpoint / "training_state.pt")

            if checkpoint_commit is not None:
                checkpoint_commit()

            print(
                f"CHECKPOINT COMMITTED | step={step + 1}",
                flush=True,
            )

    elapsed = time.perf_counter() - start

    actor_change = max_parameter_change(
        actor_before, policy
    )

    critic_change = max_parameter_change(
        critic_before, critic
    )

    policy.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    torch.save(
        critic.state_dict(),
        output_dir / "value_head.pt",
    )

    summary = {
        "algorithm": "ppo",
        "base_model": MODEL_ID,
        "peft": "lora",
        "lora_rank": 16,
        "steps": steps,
        "train_samples": len(rows),
        "batch_size": BATCH_SIZE,
        "total_rollouts": steps * BATCH_SIZE,
        "ppo_epochs": PPO_EPOCHS,
        "optimizer_updates": optimizer_updates,
        "resumed_from_step": resume_step,
        "current_session_seconds": elapsed,
        "previous_round_seconds": previous_elapsed,
        "elapsed_seconds": previous_elapsed + elapsed,
        "average_step_seconds": (previous_elapsed + elapsed) / steps,
        "parameter_change_since_resume": resume_step > 0,
        "mean_reward": mean(
            row["reward"] for row in history
        ),
        "max_lora_parameter_change": actor_change,
        "max_critic_parameter_change": critic_change,
        "actor_updated": actor_change > 0,
        "critic_updated": critic_change > 0,
        "peak_gpu_memory_gib": (
            torch.cuda.max_memory_allocated()
            / 1024**3
        ),
        "log_history": history,
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\n=== PPO Training Summary ===")
    print(json.dumps(summary, indent=2))

    return summary
