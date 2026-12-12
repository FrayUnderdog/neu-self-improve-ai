import json
import random
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from agent import AgentFlow, QwenGenerator
from metrics import exact_match
from tools import wikipedia_search

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
DATASET_ID = "PeterJinGo/nq_hotpotqa_train"
DATA_DIR = Path("/cache/week09-training")
ROOT = Path("/checkpoints/part1")
SEED = 42
GROUP_SIZE = 4
LR = 2e-5
CLIP = 0.2
BETA = 0.001
EPOCHS = 2
MAX_TURNS = 3


def key(question):
    return " ".join(question.lower().split())


def prepare_training_data():
    import pyarrow.parquet as pq

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = DATA_DIR / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        for name in ("train", "validation"):
            assert (DATA_DIR / f"{name}.jsonl").is_file()
        print(json.dumps(manifest, indent=2))
        return manifest

    revision = HfApi().dataset_info(DATASET_ID).sha
    model_path = snapshot_download(
        MODEL_ID,
        local_files_only=True,
        allow_patterns=[
            "*.json",
            "*.safetensors",
            "*.txt",
            "*.model",
            "*.jinja",
        ],
    )
    model_revision = Path(model_path).name
    assert re.fullmatch(r"[0-9a-f]{40}", model_revision)

    def load_file(filename):
        path = hf_hub_download(DATASET_ID, filename, repo_type="dataset", revision=revision)
        return pq.read_table(path, columns=["id", "question", "golden_answers", "data_source"])

    test = [r for r in load_file("test.parquet").to_pylist()
            if str(r["data_source"]).lower() == "bamboogle"]
    assert len(test) == 125
    seen = {key(r["question"]) for r in test}
    groups = {"nq": [], "hotpotqa": []}
    for r in load_file("train.parquet").to_pylist():
        source = str(r["data_source"]).lower()
        if source not in groups or not isinstance(r["question"], str):
            continue
        q = r["question"].strip()
        answers = r["golden_answers"]
        if isinstance(answers, str):
            answers = [answers]
        answers = [a.strip() for a in (answers or []) if isinstance(a, str) and a.strip()]
        if not q or not answers or key(q) in seen:
            continue
        seen.add(key(q))
        groups[source].append(dict(id=str(r["id"]), question=q, answers=answers, source=source))

    rng = random.Random(SEED)
    train, validation = [], []
    for rows in groups.values():
        rng.shuffle(rows)
        assert len(rows) >= 300
        train.extend(rows[:250])
        validation.extend(rows[250:300])
    rng.shuffle(train)
    rng.shuffle(validation)
    for name, rows in (("train", train), ("validation", validation)):
        (DATA_DIR / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows))
    manifest = dict(dataset=DATASET_ID, dataset_revision=revision, model=MODEL_ID,
                    model_revision=model_revision, seed=SEED, train_samples=len(train),
                    validation_samples=len(validation), excluded_test="Bamboogle", exact_question_overlap=0)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    return manifest


def group_advantages(rewards):
    r = torch.tensor(rewards, dtype=torch.float32)
    return ((r-r.mean()) / (r.std(unbiased=False)+1e-8)).tolist()


def action_logprobs(model, action):
    """Teacher-force the exact sampled Planner tokens; ignore prompt targets."""
    prompt, completion = action["prompt_ids"], action["completion_ids"]
    assert prompt and completion
    ids = torch.tensor([prompt + completion], device="cuda", dtype=torch.long)
    n = len(completion)
    # Last n+1 logits cover the n generated tokens (shifted by one).
    output = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                   use_cache=False, logits_to_keep=n+1)
    logits = output.logits[0, :-1].float()
    assert logits.shape[0] == n
    return -F.cross_entropy(logits, ids[0, -n:], reduction="none")


def checkpoint(root, step, policy, optimizer, history, config, commit):
    target = root / f"checkpoint-{step:04d}"
    temp = root / f".checkpoint-{step:04d}.tmp"
    import shutil
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir(parents=True)
    policy.save_pretrained(temp)
    torch.save(dict(step=step, optimizer=optimizer.state_dict(), history=history,
                    config=config, python_rng=random.getstate(),
                    torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()),
               temp / "training_state.pt")
    (temp / "COMPLETE").write_text("ok\n")
    temp.rename(target)
    commit()
    print(f"CHECKPOINT COMMITTED | {target}", flush=True)


def train(steps, run_name, resume, commit):
    assert 1 <= steps <= 500
    assert re.fullmatch(r"[A-Za-z0-9_-]+", run_name)
    random.seed(SEED)
    torch.manual_seed(SEED)
    rows = [json.loads(s) for s in (DATA_DIR / "train.jsonl").read_text().splitlines()]
    manifest = json.loads((DATA_DIR / "manifest.json").read_text())
    assert steps <= len(rows)
    config = dict(**manifest, group_size=GROUP_SIZE, lr=LR, clip=CLIP, beta=BETA,
                  epochs=EPOCHS, max_turns=MAX_TURNS, lora_rank=8)
    root = ROOT / run_name
    root.mkdir(parents=True, exist_ok=True)
    complete = sorted(p for p in root.glob("checkpoint-*") if (p / "COMPLETE").is_file())
    latest = complete[-1] if complete else None
    if latest and not resume:
        raise RuntimeError("Run exists; use --resume or a different run name")
    if resume and latest is None:
        raise RuntimeError("No completed checkpoint to resume")
    state = torch.load(latest / "training_state.pt", map_location="cpu", weights_only=True) if latest else None
    if state:
        assert state["config"] == config, "Training config changed"
        assert state["step"] < steps, "--steps is total target, not extra rounds"
    rev = manifest["model_revision"]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=rev, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=rev,
                    dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    assert float(getattr(base.config, "attention_dropout", 0.0)) == 0.0
    if latest:
        policy = PeftModel.from_pretrained(base, str(latest), is_trainable=True)
    else:
        policy = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = [p for p in policy.parameters() if p.requires_grad]
    assert trainable and all("lora_" in name for name,p in policy.named_parameters() if p.requires_grad)
    policy.print_trainable_parameters()
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.0)
    history = []
    start_step = 0
    if state:
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        start_step = state["step"]
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        print("RESUMED:", start_step, flush=True)
    agent = AgentFlow(QwenGenerator(policy, tokenizer), wikipedia_search, max_turns=MAX_TURNS)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for index in range(start_step, steps):
        t0 = time.perf_counter()
        row = rows[index]
        policy.eval()
        # All G trajectories use one unchanged behavior policy.
        rollouts = [agent.solve(row["question"], sample=True) for _ in range(GROUP_SIZE)]
        rewards = [exact_match(r["answer"], row["answers"]) if r["answer"] else 0 for r in rollouts]
        advantages = group_advantages(rewards)
        mixed = len(set(rewards)) > 1
        losses, grad_norms, clip_fracs = [], [], []
        change = 0.0
        if mixed:
            # Snapshot action probabilities BEFORE any gradient update.
            items = []
            with torch.no_grad():
                for rollout, adv in zip(rollouts, advantages):
                    actions = rollout["planner_actions"]
                    assert actions
                    for action in actions:
                        old = action_logprobs(policy, action).detach()
                        with policy.disable_adapter():
                            ref = action_logprobs(policy, action).detach()
                        items.append((action, adv, old, ref, 1/(GROUP_SIZE*len(actions))))
            before = {n:p.detach().cpu().clone() for n,p in policy.named_parameters()
                      if p.requires_grad and "lora_B" in n}
            assert before
            policy.train()  # activates gradient checkpointing; LoRA and attention dropout are zero
            for _ in range(EPOCHS):
                optimizer.zero_grad(set_to_none=True)
                epoch_loss, epoch_clip = 0.0, 0.0
                for action, adv, old, ref, weight in items:
                    new = action_logprobs(policy, action)
                    ratio = (new-old).clamp(-20,20).exp()
                    objective = torch.minimum(ratio*adv, ratio.clamp(1-CLIP,1+CLIP)*adv)
                    d = (ref-new).clamp(-20,20)
                    kl = torch.expm1(d)-d  # sampled nonnegative KL estimator
                    loss = weight * (-objective+BETA*kl).mean()
                    assert torch.isfinite(loss)
                    loss.backward()  # one turn at a time; accumulate whole-group gradients
                    epoch_loss += loss.item()
                    epoch_clip += weight*((ratio.detach()-1).abs()>CLIP).float().mean().item()
                norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
                optimizer.step()
                losses.append(epoch_loss)
                grad_norms.append(float(norm))
                clip_fracs.append(epoch_clip)
            change = max((p.detach().cpu()-before[n]).abs().max().item()
                         for n,p in policy.named_parameters() if n in before)
        # Equal reward groups have no relative task signal; skip their updates entirely.
        record = dict(step=index+1, question_id=row["id"], source=row["source"], rewards=rewards,
                      reward=sum(rewards)/GROUP_SIZE, advantages=advantages, mixed_reward_group=mixed,
                      optimizer_updates=len(losses), loss=sum(losses)/len(losses) if losses else None,
                      grad_norm=max(grad_norms) if grad_norms else None,
                      clip_fraction=sum(clip_fracs)/len(clip_fracs) if clip_fracs else None,
                      max_lora_change=change, avg_turns=sum(r["turns"] for r in rollouts)/GROUP_SIZE,
                      seconds=time.perf_counter()-t0)
        history.append(record)
        eta = (time.perf_counter()-start)/(index+1-start_step)*(steps-index-1)/60
        print("FLOW_GRPO", json.dumps(record), f"ETA={eta:.1f}min", flush=True)
        if (index+1) % 5 == 0 or index+1 in (1, steps):
            checkpoint(root, index+1, policy, optimizer, history, config, commit)
    summary = dict(algorithm="flow-grpo", config=config, steps=steps,
                   total_rollouts=steps*GROUP_SIZE,
                   mixed_reward_groups=sum(r["mixed_reward_group"] for r in history),
                   optimizer_updates=sum(r["optimizer_updates"] for r in history),
                   parameters_updated=any(r["max_lora_change"]>0 for r in history),
                   max_lora_change=max(r["max_lora_change"] for r in history),
                   mean_reward=sum(r["reward"] for r in history)/steps,
                   elapsed_seconds=sum(r["seconds"] for r in history),
                   peak_gpu_memory_gib=torch.cuda.max_memory_allocated()/1024**3,
                   adapter_path=str(root/f"checkpoint-{steps:04d}"), history=history)
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    commit()
    print("=== Flow-GRPO Summary ===")
    print(json.dumps({k:v for k,v in summary.items() if k!="history"}, indent=2))
    return summary
