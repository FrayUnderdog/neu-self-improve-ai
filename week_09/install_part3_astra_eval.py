"""Install one-shot weight validation/evaluation without modifying baseline code."""
from pathlib import Path

ROOT = Path.cwd()
app = ROOT / 'modal_wsp.py'
assert app.is_file() and (ROOT/'wsp/ppo_baselines.py').is_file(), 'Run from week_09 after baseline setup.'
envs = ('CartPole-v1','Acrobot-v1','FrozenLake-v1','CliffWalking-v1','Blackjack-v1')
for env in envs:
    for name in ('weights.json','response.json','request_metadata.json'):
        assert (ROOT/'results/part3/astra'/env/name).is_file(), (env,name)

runner = '''import hashlib
import json
import math
from pathlib import Path
import gymnasium as gym
import torch
from ppo_core import PolicyNetwork, make_env, get_env_dimensions
from ppo_baselines import evaluate_policy, save_json, EVAL_SEEDS


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key}")
        obj[key] = value
    return obj


def load_sparse(policy, weights):
    state = policy.state_dict()
    if type(weights) is not dict or set(weights) != set(state):
        raise ValueError("Unexpected tensor names")
    counts = {}
    for name, original in state.items():
        tensor = torch.zeros_like(original)
        entries = weights[name]
        if type(entries) is not list:
            raise ValueError(f"{name}: expected list")
        seen = set()
        for entry in entries:
            if type(entry) is not list or len(entry) != tensor.ndim + 1:
                raise ValueError(f"{name}: invalid entry {entry!r}")
            idx, value = tuple(entry[:-1]), entry[-1]
            if any(type(i) is not int or not 0 <= i < dim for i, dim in zip(idx,tensor.shape)):
                raise ValueError(f"{name}: index out of range {idx}")
            if idx in seen:
                raise ValueError(f"{name}: duplicate index {idx}")
            if type(value) not in (int,float) or not math.isfinite(value):
                raise ValueError(f"{name}: nonfinite/non-numeric weight")
            seen.add(idx)
            tensor[idx] = value
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{name}: nonfinite after float32 conversion")
        state[name] = tensor
        counts[name] = int(torch.count_nonzero(tensor).item())
    policy.load_state_dict(state, strict=True)
    return counts


def run(root, inputs, dest, commit):
    dest.mkdir(parents=True, exist_ok=True)
    baselines = read(root / "comparison.json")
    assert len(baselines) == 5
    rows = []
    for b in baselines:
        env_id = b["environment"]
        folder = root / env_id
        inp = inputs / env_id
        out = dest / env_id
        out.mkdir(exist_ok=True)
        row = dict(environment=env_id, ppo_mean=b["eval_mean_return"],
                   ppo_std=b["eval_std_return"], status="failed")
        try:
            spec = read(folder/"spec.json")
            sig = b["signature"]
            assert sig["spec"] == spec
            assert sig["torch_version"] == str(torch.__version__)
            assert spec["gymnasium_version"] == gym.__version__
            assert sig["source_sha256"] == sha(Path(__file__).with_name("ppo_core.py"))
            assert b["checkpoint_sha256"] == sha(folder/"ppo.pt")
            seeds = b["evaluation"]["seeds"]
            assert seeds == sig["eval_seeds"] == EVAL_SEEDS
            assert len(b["evaluation"]["returns"]) == len(seeds) == 100
            meta = read(inp/"request_metadata.json")
            raw = read(inp/"response.json")
            row.update(model=raw.get("model"), response_id=raw.get("id"), usage=raw.get("usage"))
            assert meta["environment"] == env_id
            assert meta["prompt_sha256"] == sha(folder/"astra_prompt.txt"), "Prompt hash mismatch"
            assert meta["tools"] == []
            assert raw["status"] == "completed"
            assert isinstance(raw.get("model"), str) and raw["model"], "Missing actual model ID"
            assert not any(o.get("type") not in ("reasoning","message") for o in raw.get("output", [])), "Unexpected response item (possible tool call)"
            text = "\\n".join(c["text"] for o in raw.get("output", []) if o.get("type")=="message" for c in o.get("content", []) if c.get("type")=="output_text")
            weights = json.loads(text, object_pairs_hook=unique_object)
            assert weights == read(inp/"weights.json"), "Saved weights differ from raw response"
            env = make_env(env_id)
            try:
                d,a = get_env_dimensions(env)
                assert (d,a) == (spec["state_dim"],spec["action_dim"])
            finally:
                env.close()
            policy = PolicyNetwork(d,a)
            assert {k:list(v.shape) for k,v in policy.state_dict().items()} == spec["shapes"]
            counts = load_sparse(policy, weights)
            torch.save(policy.state_dict(), out/"astra.pt")
            evaluation = evaluate_policy(env_id, policy, seeds)
            m = evaluation["mean_return"]
            p = b["eval_mean_return"]
            row.update(status="ok", astra_mean=m, astra_std=evaluation["std_return"],
                       delta=m-p, winner="Astra" if m>p else "PPO" if m<p else "Tie",
                       nonzero_counts=counts, evaluation=evaluation,
                       weights_sha256=sha(inp/"weights.json"), prompt_sha256=meta["prompt_sha256"])
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        save_json(out/"summary.json",row)
        rows.append(row)
        commit()
        print(env_id, row["status"], "PPO=", row["ppo_mean"], "Astra=", row.get("astra_mean"), row.get("winner",row.get("error")), flush=True)
    save_json(dest/"comparison.json", rows)
    commit()
    print("ALL ASTRA EVALUATIONS ATTEMPTED", flush=True)
    print("Successful:",sum(r["status"]=="ok" for r in rows),"/",len(rows),flush=True)
    return [{k:v for k,v in r.items() if k not in ("evaluation","usage")} for r in rows]
'''
# Mount only the known generation output directory; no API secret is required.
extension = '''
# BEGIN ASTRA EVALUATION
astra_image = (image
    .add_local_file(ROOT / "wsp/astra_eval.py", "/app/astra_eval.py")
    .add_local_dir(ROOT / "results/part3/astra", "/app/astra_inputs"))

@app.function(image=astra_image, cpu=2, memory=4096, timeout=1800, volumes={"/wsp": volume})
def evaluate_astra():
    from astra_eval import run
    return run(Path("/wsp/baselines"), Path("/app/astra_inputs"), Path("/wsp/astra-eval"), volume.commit)
# END ASTRA EVALUATION
'''
path = ROOT/'wsp/astra_eval.py'
source = app.read_text(encoding='utf-8')
if '# BEGIN ASTRA EVALUATION' not in source:
    source += extension
elif extension.strip() not in source:
    raise SystemExit('Existing Astra entrypoint differs; refusing to overwrite.')
if path.exists() and path.read_text(encoding='utf-8') != runner:
    raise SystemExit('Existing astra_eval.py differs; refusing to overwrite.')
compile(runner, str(path), 'exec')
compile(source, str(app), 'exec')
path.write_text(runner,encoding='utf-8')
app.write_text(source,encoding='utf-8')
print('Ready: wsp/astra_eval.py')
print('Ready: modal_wsp.py::evaluate_astra')
print('Syntax checks passed. No cloud task started.')
