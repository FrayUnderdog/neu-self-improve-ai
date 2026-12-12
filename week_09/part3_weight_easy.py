"""Batch manual-chat weight generation, then run existing Modal evaluator."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path.cwd()
BASE = ROOT / 'results/part3/ppo-baselines'
DEST = ROOT / 'results/part3/weight-generation'
ENVS = ['CartPole-v1', 'Acrobot-v1', 'FrozenLake-v1', 'CliffWalking-v1', 'Blackjack-v1']
INSTALLER = '"""Install one-shot evaluation for manually collected LLM weight responses."""\nfrom pathlib import Path\n\nROOT = Path.cwd()\napp = ROOT / \'modal_wsp.py\'\nassert app.is_file() and (ROOT/\'wsp/ppo_baselines.py\').is_file(), \'Run from week_09 after baseline setup.\'\nenvs = (\'CartPole-v1\',\'Acrobot-v1\',\'FrozenLake-v1\',\'CliffWalking-v1\',\'Blackjack-v1\')\ninputs = ROOT/\'results/part3/weight-generation\'\nassert (inputs/\'model_label.txt\').is_file(), \'Record the model label first.\'\nassert (inputs/\'model_label.txt\').read_text().strip(), \'Empty model label.\'\nfor env in envs:\n    assert (inputs/env/\'response.txt\').is_file(), (env,\'response.txt\')\n    assert (inputs/env/\'prompt_sha256.txt\').is_file(), (env,\'prompt_sha256.txt\')\n\nrunner = \'\'\'import hashlib\nimport json\nimport math\nfrom pathlib import Path\nimport gymnasium as gym\nimport torch\nfrom ppo_core import PolicyNetwork, make_env, get_env_dimensions\nfrom ppo_baselines import evaluate_policy, save_json, EVAL_SEEDS\n\n\ndef sha(path):\n    return hashlib.sha256(path.read_bytes()).hexdigest()\n\n\ndef read(path):\n    return json.loads(path.read_text(encoding="utf-8"))\n\n\ndef unique_object(pairs):\n    obj = {}\n    for key, value in pairs:\n        if key in obj:\n            raise ValueError(f"Duplicate JSON key: {key}")\n        obj[key] = value\n    return obj\n\n\ndef load_sparse(policy, weights):\n    state = policy.state_dict()\n    if type(weights) is not dict or set(weights) != set(state):\n        raise ValueError("Unexpected tensor names")\n    counts = {}\n    for name, original in state.items():\n        tensor = torch.zeros_like(original)\n        entries = weights[name]\n        if type(entries) is not list:\n            raise ValueError(f"{name}: expected list")\n        seen = set()\n        for entry in entries:\n            if type(entry) is not list or len(entry) != tensor.ndim + 1:\n                raise ValueError(f"{name}: invalid entry {entry!r}")\n            idx, value = tuple(entry[:-1]), entry[-1]\n            if any(type(i) is not int or not 0 <= i < dim for i, dim in zip(idx,tensor.shape)):\n                raise ValueError(f"{name}: index out of range {idx}")\n            if idx in seen:\n                raise ValueError(f"{name}: duplicate index {idx}")\n            if type(value) not in (int,float) or not math.isfinite(value):\n                raise ValueError(f"{name}: nonfinite/non-numeric weight")\n            seen.add(idx)\n            tensor[idx] = value\n        if not torch.isfinite(tensor).all():\n            raise ValueError(f"{name}: nonfinite after float32 conversion")\n        state[name] = tensor\n        counts[name] = int(torch.count_nonzero(tensor).item())\n    policy.load_state_dict(state, strict=True)\n    return counts\n\n\ndef run(root, inputs, dest, commit):\n    dest.mkdir(parents=True, exist_ok=True)\n    baselines = read(root / "comparison.json")\n    assert len(baselines) == 5\n    rows = []\n    for b in baselines:\n        env_id = b["environment"]\n        folder = root / env_id\n        inp = inputs / env_id\n        out = dest / env_id\n        out.mkdir(exist_ok=True)\n        row = dict(environment=env_id, ppo_mean=b["eval_mean_return"],\n                   ppo_std=b["eval_std_return"], status="failed")\n        try:\n            spec = read(folder/"spec.json")\n            sig = b["signature"]\n            assert sig["spec"] == spec\n            assert sig["torch_version"] == str(torch.__version__)\n            assert spec["gymnasium_version"] == gym.__version__\n            assert sig["source_sha256"] == sha(Path(__file__).with_name("ppo_core.py"))\n            assert b["checkpoint_sha256"] == sha(folder/"ppo.pt")\n            seeds = b["evaluation"]["seeds"]\n            assert seeds == sig["eval_seeds"] == EVAL_SEEDS\n            assert len(b["evaluation"]["returns"]) == len(seeds) == 100\n            model_label = (inputs/"model_label.txt").read_text(encoding="utf-8").strip()\n            prompt_hash = (inp/"prompt_sha256.txt").read_text().strip()\n            assert prompt_hash == sha(folder/"astra_prompt.txt"), "Prompt hash mismatch"\n            response_path = inp/"response.txt"\n            row.update(model_label=model_label, collection="manual_chat", prompt_sha256=prompt_hash,\n                       response_sha256=sha(response_path), tool_use_verification="not independently verified")\n            text = response_path.read_text(encoding="utf-8-sig").strip()\n            if text.startswith("```") and text.endswith("```"):\n                lines = text.splitlines()\n                if lines[0].strip().lower() in ("```json", "```") and lines[-1].strip() == "```":\n                    text = "\\\\n".join(lines[1:-1])\n            weights = json.loads(text, object_pairs_hook=unique_object)\n            save_json(out/"weights.json", weights)\n            env = make_env(env_id)\n            try:\n                d,a = get_env_dimensions(env)\n                assert (d,a) == (spec["state_dim"],spec["action_dim"])\n            finally:\n                env.close()\n            policy = PolicyNetwork(d,a)\n            assert {k:list(v.shape) for k,v in policy.state_dict().items()} == spec["shapes"]\n            counts = load_sparse(policy, weights)\n            torch.save(policy.state_dict(), out/"generated.pt")\n            evaluation = evaluate_policy(env_id, policy, seeds)\n            m = evaluation["mean_return"]\n            p = b["eval_mean_return"]\n            row.update(status="ok", generated_mean=m, generated_std=evaluation["std_return"],\n                       delta=m-p, winner="LLM" if m>p else "PPO" if m<p else "Tie",\n                       nonzero_counts=counts, evaluation=evaluation,\n                       weights_sha256=sha(out/"weights.json"))\n        except Exception as exc:\n            row["error"] = f"{type(exc).__name__}: {exc}"\n        save_json(out/"summary.json",row)\n        rows.append(row)\n        commit()\n        print(env_id, row["status"], "PPO=", row["ppo_mean"], "LLM=", row.get("generated_mean"), row.get("winner",row.get("error")), flush=True)\n    save_json(dest/"comparison.json", rows)\n    commit()\n    print("ALL WEIGHT EVALUATIONS ATTEMPTED", flush=True)\n    print("Successful:",sum(r["status"]=="ok" for r in rows),"/",len(rows),flush=True)\n    return [{k:v for k,v in r.items() if k not in ("evaluation","usage")} for r in rows]\n\'\'\'\n# Mount only the known generation output directory; no API secret is required.\nextension = \'\'\'\n# BEGIN WEIGHT EVALUATION\nweight_eval_image = (image\n    .add_local_file(ROOT / "wsp/weight_eval.py", "/app/weight_eval.py")\n    .add_local_dir(ROOT / "results/part3/weight-generation", "/app/weight_inputs"))\n\n@app.function(image=weight_eval_image, cpu=2, memory=4096, timeout=1800, volumes={"/wsp": volume})\ndef evaluate_weights():\n    from weight_eval import run\n    return run(Path("/wsp/baselines"), Path("/app/weight_inputs"), Path("/wsp/weight-eval"), volume.commit)\n# END WEIGHT EVALUATION\n\'\'\'\npath = ROOT/\'wsp/weight_eval.py\'\nsource = app.read_text(encoding=\'utf-8\')\nif \'# BEGIN WEIGHT EVALUATION\' not in source:\n    source += extension\nelif extension.strip() not in source:\n    raise SystemExit(\'Existing weight evaluation entrypoint differs; refusing to overwrite.\')\nif path.exists() and path.read_text(encoding=\'utf-8\') != runner:\n    raise SystemExit(\'Existing weight_eval.py differs; refusing to overwrite.\')\ncompile(runner, str(path), \'exec\')\ncompile(source, str(app), \'exec\')\npath.write_text(runner,encoding=\'utf-8\')\napp.write_text(source,encoding=\'utf-8\')\nprint(\'Ready: wsp/weight_eval.py\')\nprint(\'Ready: modal_wsp.py::evaluate_weights\')\nprint(\'Syntax checks passed. No cloud task started.\')\n'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unique(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f'Duplicate JSON key: {k}')
        obj[k] = v
    return obj


def prepare():
    if not all((BASE/e/'astra_prompt.txt').is_file() for e in ENVS):
        raise SystemExit(f'Expected all five baseline prompts under {BASE}')
    if any((DEST/e/'response.txt').exists() for e in ENVS):
        raise SystemExit('Existing responses found. Refusing to replace a recorded generation attempt.')
    DEST.mkdir(parents=True, exist_ok=True)
    instructions = 'You have five independent neural-network weight programming tasks below. Solve each analytically, without tools, execution, training, rollouts, search, environment feedback, or PPO weights/scores. Do not share weights across tasks. Follow each task’s exact sparse tensor format, except combine all five answers into ONE JSON object whose keys are the five exact environment IDs and whose values are the corresponding four-tensor JSON objects. Output only this object, no explanations or markdown. Do not omit any task. All weights must be actual finite numbers.\n'
    parts = [instructions]
    hashes = {}
    for e in ENVS:
        folder = DEST/e
        folder.mkdir(exist_ok=True)
        data = (BASE/e/'astra_prompt.txt').read_bytes()
        (folder/'prompt.txt').write_bytes(data)
        hashes[e] = sha(data)
        (folder/'prompt_sha256.txt').write_text(hashes[e]+'\n')
        parts.append(f'\n===== BEGIN TASK {e} =====\n'+data.decode('utf-8')+f'\n===== END TASK {e} =====\n')
    combined = ''.join(parts)
    raw = combined.encode('utf-8')
    (DEST/'combined_prompt.txt').write_bytes(raw)
    manifest = {'collection':'single_manual_chat_five_tasks','combined_prompt_sha256':sha(raw),'individual_prompt_sha256':hashes,'feedback':'none requested','model_label_verification':'self-reported UI label'}
    (DEST/'generation_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    try:
        subprocess.run(['clip.exe'], input=combined.encode('utf-16'), check=True)
        print('READY: Combined prompt copied to Windows clipboard.')
    except (OSError, subprocess.CalledProcessError):
        print('Clipboard unavailable. Open results/part3/weight-generation/combined_prompt.txt and copy all text.')
    print(f'Prompt saved: {DEST/"combined_prompt.txt"} ({len(raw):,} bytes)')
    print('Open a new chat outside this project, preferably Temporary Chat; paste and submit once.')


def validate(e, weights):
    spec=json.loads((BASE/e/'spec.json').read_text())
    shapes=spec['shapes']
    if type(weights) is not dict or set(weights) != set(shapes):
        raise ValueError('Unexpected tensor names')
    for name, dims in shapes.items():
        entries=weights[name]
        if type(entries) is not list:
            raise ValueError(f'{name}: expected list')
        seen=set()
        for entry in entries:
            if type(entry) is not list or len(entry)!=len(dims)+1:
                raise ValueError(f'{name}: wrong entry length')
            idx=tuple(entry[:-1]); value=entry[-1]
            if any(type(i) is not int or not 0<=i<d for i,d in zip(idx,dims)):
                raise ValueError(f'{name}: invalid index {idx}')
            if idx in seen:
                raise ValueError(f'{name}: duplicate index {idx}')
            if type(value) not in (int,float) or not math.isfinite(value) or abs(value)>3.4028234663852886e38:
                raise ValueError(f'{name}: invalid number')
            seen.add(idx)


def collect():
    manifest_path=DEST/'generation_manifest.json'
    if not manifest_path.is_file():
        raise SystemExit('Run prepare first.')
    manifest=json.loads(manifest_path.read_text())
    assert sha((DEST/'combined_prompt.txt').read_bytes())==manifest['combined_prompt_sha256'], 'Prompt changed'
    for e in ENVS:
        assert sha((BASE/e/'astra_prompt.txt').read_bytes())==manifest['individual_prompt_sha256'][e], 'Baseline prompt changed'
    raw_path=DEST/'combined_response.txt'
    if raw_path.exists():
        print('Using previously recorded response; not overwriting it.')
        raw=raw_path.read_text(encoding='utf-8-sig')
    else:
        try:
            raw=subprocess.check_output(['powershell.exe','-NoProfile','-Command','[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); [Console]::Write((Get-Clipboard -Raw))']).decode('utf-8-sig')
        except (OSError,subprocess.CalledProcessError,UnicodeError) as exc:
            raise SystemExit(f'Could not read clipboard: {exc}. Save the complete original response as {raw_path} and rerun collect.')
    text=raw.strip()
    if text.startswith('```') and text.endswith('```'):
        lines=text.splitlines()
        if lines[0].strip().lower() in ('```json','```') and lines[-1].strip()=='```':
            text='\n'.join(lines[1:-1])
    try:
        obj=json.loads(text,object_pairs_hook=unique)
        if type(obj) is not dict or set(obj)!=set(ENVS):
            raise ValueError('Expected five exact environment IDs as top-level keys')
    except (ValueError,TypeError) as exc:
        if not raw_path.exists():
            # Do not silently modify generated values. Keep an invalid clipboard attempt for inspection.
            (DEST/'clipboard_parse_error.txt').write_text(raw,encoding='utf-8')
        raise SystemExit(f'Could not split clipboard JSON: {exc}. Copy the complete original model answer (not the prompt) and rerun collect; do not ask for new weights.')
    if not raw_path.exists():
        raw_path.write_text(raw,encoding='utf-8')
    model_path=DEST/'model_label.txt'
    if model_path.exists() and model_path.read_text().strip():
        model=model_path.read_text().strip()
    else:
        model=input('Exact model name shown in the chat (include reasoning mode if shown): ').strip()
        if not model:
            raise SystemExit('Model label is required; rerun collect.')
        model_path.write_text(model+'\n',encoding='utf-8')
    manifest.update(model_label=model,combined_response_sha256=sha(raw_path.read_bytes()))
    for e in ENVS:
        try:
            validate(e,obj[e]); print(e, 'VALID')
        except (ValueError,TypeError,OverflowError) as exc:
            print(e, 'INVALID (will be recorded in evaluation):',exc)
        # Keep generated numbers unchanged; only split and reformat JSON.
        out=DEST/e/'response.txt'
        data=json.dumps(obj[e],indent=2,ensure_ascii=False)+'\n'
        if out.exists() and json.loads(out.read_text()) != obj[e]:
            raise SystemExit(f'Existing response differs: {out}; refusing overwrite')
        out.write_text(data,encoding='utf-8')
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    exec(compile(INSTALLER,'embedded_install_part3_weight_eval.py','exec'),{'__name__':'__main__'})
    cli=ROOT.parent/'week_08/.venv/bin/modal'
    cmd=[str(cli),'run','--detach','modal_wsp.py::evaluate_weights']
    print('Starting Modal CPU evaluation:', ' '.join(cmd), flush=True)
    with (ROOT/'results/part3/weight-eval.log').open('a',encoding='utf-8') as log:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
            for line in proc.stdout:
                print(line,end='',flush=True)
                log.write(line); log.flush()
            code=proc.wait()
    if code:
        raise SystemExit(code)


if __name__=='__main__':
    if not (ROOT/'modal_wsp.py').is_file():
        raise SystemExit('Run from week_09.')
    if len(sys.argv)!=2 or sys.argv[1] not in ('start','prepare','collect'):
        raise SystemExit('Usage: python3 part3_weight_easy.py start|prepare|collect')
    if sys.argv[1]=='start':
        prepare()
        input('After copying the complete model answer, return here and press Enter (do not copy another command): ')
        collect()
    else:
        {'prepare':prepare,'collect':collect}[sys.argv[1]]()
