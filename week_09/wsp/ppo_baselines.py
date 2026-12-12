import hashlib
import inspect
import json
from pathlib import Path
from statistics import mean, stdev
import time

import gymnasium as gym
import numpy as np
import torch
from ppo_core import (ENV_CONFIGS, EXPERIMENT_CONFIGS, PPO_CONFIG, HIDDEN_DIM,
    make_env, get_env_dimensions, encode_state, PolicyNetwork, train_ppo)

TRAIN_SEED = 42
EVAL_SEEDS = list(range(10000, 10100))


def json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(
        f"Unsupported JSON type: {type(obj).__name__}"
    )


def save_json(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False, default=json_default), encoding="utf-8")
    temp.replace(path)


@torch.no_grad()
def evaluate_policy(env_id, policy, seeds):
    # Match the sampled action convention used in Experiment 5.
    env = make_env(env_id)
    policy.eval()
    returns = []
    try:
        for seed in seeds:
            torch.manual_seed(seed)
            state, _ = env.reset(seed=seed)
            total = 0.0
            for _ in range(10000):
                action = policy.distribution(encode_state(env, state)).sample().item()
                state, reward, terminated, truncated, _ = env.step(action)
                total += float(reward)
                if terminated or truncated:
                    break
            returns.append(total)
    finally:
        env.close()
    return {"episodes": len(seeds), "seeds": list(seeds), "mean_return": mean(returns),
            "std_return": stdev(returns) if len(returns) > 1 else 0.0, "returns": returns}


def describe_encoding(space):
    if isinstance(space, gym.spaces.Discrete):
        return f"One-hot of length {space.n}, index = value - {space.start}."
    if isinstance(space, gym.spaces.Tuple):
        return "Concatenated in order: " + "; ".join(describe_encoding(s) for s in space.spaces)
    if isinstance(space, gym.spaces.Box):
        return f"Raw numeric values, flattened in row-major order, shape {space.shape}. No normalization."
    raise ValueError(f"Unsupported observation space {space}")


def write_spec(env_id, folder):
    env = make_env(env_id)
    try:
        d, a = get_env_dimensions(env)
        policy = PolicyNetwork(d, a)
        shapes = {k: list(v.shape) for k, v in policy.state_dict().items()}
        spec = {"environment": env_id, "env_kwargs": ENV_CONFIGS[env_id], "state_dim": d,
            "action_dim": a, "hidden_dim": HIDDEN_DIM, "observation_space": str(env.observation_space),
            "encoding": describe_encoding(env.observation_space), "shapes": shapes,
            "architecture": "Linear -> ReLU -> Linear", "action_selection": "Categorical(logits) sampling",
            "max_episode_steps": env.spec.max_episode_steps, "gymnasium_version": gym.__version__}
        # Convert NumPy values to native Python types.
        spec = json.loads(json.dumps(
            spec, default=json_default, allow_nan=False
        ))
        save_json(folder / "spec.json", spec)
        source = inspect.getsource(type(env.unwrapped))
        prompt = """You are a weight-space programmer. Design a policy network from scratch for the game below. No tools, code execution, training, search, rollouts, gradient updates, or environment feedback. Do not request evaluation results or PPO weights. Reason analytically and output one JSON object only. The four tensors start with all zeros. Supply sparse nonzero entries in this exact format: {"network.0.weight": [[row,col,value]], "network.0.bias": [[index,value]], "network.2.weight": [[row,col,value]], "network.2.bias": [[index,value]]}. Use zero-based indices, finite numbers, and no duplicate indices. Empty lists are allowed. Unspecified entries remain zero. No executable code. Maximize undiscounted episode return. Both policies are evaluated by sampling Categorical(logits) actions, not argmax. The provided Gymnasium source describes the environment, but the observation is encoded as in the spec. Output actual numerical weights, not an algorithm to compute them.

SPEC:
""" + json.dumps(spec, indent=2) + "\n\nENVIRONMENT SOURCE:\n" + source
        (folder / "astra_prompt.txt").write_text(prompt, encoding="utf-8")
        return spec
    finally:
        env.close()


def run_all(root, smoke=False, commit=lambda: None):
    root.mkdir(parents=True, exist_ok=True)
    summaries = []
    envs = ["CartPole-v1"] if smoke else list(EXPERIMENT_CONFIGS)
    for env_id in envs:
        folder = root / env_id
        folder.mkdir(exist_ok=True)
        episodes = 2 if smoke else EXPERIMENT_CONFIGS[env_id]["episodes"]
        seeds = EVAL_SEEDS[:3] if smoke else EVAL_SEEDS
        spec = write_spec(env_id, folder)
        signature = {"spec": spec, "episodes": episodes, "seed": TRAIN_SEED, "ppo_config": PPO_CONFIG,
                     "torch_version": str(torch.__version__), "eval_seeds": seeds,
                     "source_sha256": hashlib.sha256(Path(__file__).with_name("ppo_core.py").read_bytes()).hexdigest()}
        summary_path = folder / "summary.json"
        ckpt = folder / "ppo.pt"
        if summary_path.is_file() and ckpt.is_file():
            saved = json.loads(summary_path.read_text())
            assert saved["signature"] == signature, f"Config changed for {env_id}"
            assert saved["checkpoint_sha256"] == hashlib.sha256(ckpt.read_bytes()).hexdigest()
            summaries.append(saved)
            print("SKIP completed:", env_id, flush=True)
            continue
        print(f"START {env_id} | episodes={episodes}", flush=True)
        result = train_ppo(env_id, episodes=episodes, seed=TRAIN_SEED, config=PPO_CONFIG)
        policy = result.pop("policy")
        critic = result.pop("value_net")
        assert len(result["rewards"]) == episodes
        assert np.isfinite(result["rewards"]).all()
        assert all(torch.isfinite(v).all() for v in policy.state_dict().values())
        temp = folder / "ppo.pt.tmp"
        torch.save({"policy_state_dict": policy.state_dict(), "value_state_dict": critic.state_dict(), "signature": signature}, temp)
        temp.replace(ckpt)
        # Evaluate a reloaded model, not the in-memory training policy.
        reloaded = PolicyNetwork(spec["state_dim"], spec["action_dim"])
        reloaded.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True)["policy_state_dict"])
        evaluation = evaluate_policy(env_id, reloaded, seeds)
        save_json(folder / "training.json", result)
        summary = {"environment": env_id, "signature": signature, "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
                   "training_seconds": result["training_time"], "training_episodes": episodes,
                   "total_steps": result["total_steps"], "eval_mean_return": evaluation["mean_return"],
                   "eval_std_return": evaluation["std_return"], "evaluation": evaluation}
        save_json(summary_path, summary)
        commit()
        summaries.append(summary)
        print(f"DONE {env_id} | mean={evaluation['mean_return']:.4f} | training={result['training_time']:.1f}s", flush=True)
    save_json(root / "comparison.json", summaries)
    commit()
    print("ALL BASELINES COMPLETE", flush=True)
    return [{k: r[k] for k in ("environment", "training_seconds", "eval_mean_return", "eval_std_return")} for r in summaries]
