"""Independent sixth-environment test: CPU PPO vs one-shot sparse weights."""
import hashlib
import inspect
import json
import math
from pathlib import Path
import statistics
import time
import modal

APP = modal.App("leo-info7375-week09-sixth")
volume = modal.Volume.from_name("leo-info7375-week09-wsp")
image = (modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libegl1", "libglfw3")
    .pip_install("torch==2.15.0+cpu", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("gymnasium[mujoco]==1.4.0", "mujoco==3.3.7", "stable-baselines3==2.9.0", "imageio", "packaging>=23.0"))
ROOT = Path('/wsp/sixth-halfcheetah')
ENV = 'HalfCheetah-v5'
SEEDS = list(range(10000,10100))
STEPS = 500_000


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup():
    import gymnasium as gym
    import torch
    import mujoco
    import stable_baselines3 as sb3
    torch.set_num_threads(1)
    env = gym.make(ENV)
    d, a = env.observation_space.shape[0], env.action_space.shape[0]
    assert (d,a)==(17,6), (d,a)
    spec = dict(environment=ENV, observation_dim=d, action_dim=a,
        hidden_dim=64, architecture='Linear(17,64) -> ReLU -> Linear(64,6)',
        observation_encoding='raw float32, no normalization',
        action_selection='sample independent Normal(mean, exp(log_std)), then clip to [-1,1]',
        observation_structure=env.unwrapped.observation_structure,
        action_low=env.action_space.low.tolist(), action_high=env.action_space.high.tolist(),
        max_episode_steps=env.spec.max_episode_steps,
        shapes={'network.0.weight':[64,d], 'network.0.bias':[64],
                'network.2.weight':[a,64], 'network.2.bias':[a], 'log_std':[a]},
        versions=dict(torch=str(torch.__version__), gymnasium=gym.__version__,
                      mujoco=mujoco.__version__, sb3=sb3.__version__))
    # Some Gymnasium metadata may include NumPy scalar values.
    spec = json.loads(json.dumps(spec, default=lambda x:x.tolist(), allow_nan=False))
    return env, spec


def prepare(env,spec):
    folder=ROOT/'task'; folder.mkdir(parents=True, exist_ok=True)
    source=inspect.getsource(type(env.unwrapped))
    xml=Path(env.unwrapped.fullpath).read_text(encoding='utf-8')
    prompt='''You are a one-shot weight-space programmer. Design a neural policy from scratch for the game below. No tools, code execution, search, training, gradient updates, rollouts or environment feedback. Do not request PPO weights or scores. Reason analytically. Output ONLY a JSON object with exactly these five keys: {"network.0.weight": [[row,col,value]], "network.0.bias": [[index,value]], "network.2.weight": [[row,col,value]], "network.2.bias": [[index,value]], "log_std": [[index,value]]}. All tensors start at zero; omitted entries remain zero. Use zero-based indices, finite numeric values, no duplicate indices, no executable code. For log_std use values between -10 and 2 inclusive. The actor predicts six Gaussian means, and log_std is a state-independent vector; actions are sampled then clipped as specified. Maximize undiscounted episode return.\n\nSPEC:\n'''+json.dumps(spec,indent=2)+'\n\nGYMNASIUM SOURCE:\n'+source+'\n\nMUJOCO XML:\n'+xml
    path=folder/'prompt.txt'
    if path.exists():
        assert path.read_text(encoding='utf-8')==prompt, 'Existing prompt changed'
    else:
        path.write_text(prompt,encoding='utf-8')
    save(folder/'spec.json',spec)
    volume.commit()
    print('PROMPT READY:',path,flush=True)


def build(spec, weights):
    import torch
    from torch import nn
    assert isinstance(weights,dict) and set(weights)==set(spec['shapes']), 'Wrong tensor names'
    tensors={}
    for name, dims in spec['shapes'].items():
        t=torch.zeros(dims,dtype=torch.float32); seen=set()
        if type(weights[name]) is not list: raise ValueError(name+' must be a list')
        for e in weights[name]:
            if type(e) is not list or len(e)!=len(dims)+1: raise ValueError('Invalid entry in '+name)
            idx=tuple(e[:-1]); value=e[-1]
            if any(type(i) is not int or not 0<=i<d for i,d in zip(idx,dims)) or idx in seen:
                raise ValueError('Invalid/duplicate index '+name+str(idx))
            if type(value) not in (float,int) or not math.isfinite(value) or abs(value)>3.4028234663852886e38:
                raise ValueError('Invalid value '+name)
            if name=='log_std' and not -10<=value<=2: raise ValueError('log_std outside specified range')
            seen.add(idx); t[idx]=value
        tensors[name]=t
    actor=nn.Sequential(nn.Linear(17,64),nn.ReLU(),nn.Linear(64,6))
    actor.load_state_dict({k.removeprefix('network.'):v for k,v in tensors.items() if k!='log_std'})
    actor.eval()
    return actor,tensors['log_std'],tensors


def evaluate_actor(actor,log_std):
    import torch
    import gymnasium as gym
    import numpy as np
    env=gym.make(ENV); returns=[]
    try:
        with torch.no_grad():
            for seed in SEEDS:
                torch.manual_seed(seed)
                obs,_=env.reset(seed=seed); total=0.0
                while True:
                    mu=actor(torch.as_tensor(obs,dtype=torch.float32))
                    action=(mu+log_std.exp()*torch.randn_like(mu)).clamp(-1,1).numpy()
                    obs,r,term,trunc,_=env.step(action)
                    total+=float(r)
                    if term or trunc: break
                assert math.isfinite(total)
                returns.append(total)
    finally:
        env.close()
    return dict(seeds=SEEDS, returns=returns, mean=statistics.mean(returns), std=statistics.stdev(returns))


@APP.function(image=image,cpu=2,memory=4096,timeout=7200,volumes={'/wsp':volume})
def train():
    import torch
    from torch import nn
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    env,spec=setup()
    try:
        prepare(env,spec)
        folder=ROOT/'ppo'; folder.mkdir(parents=True,exist_ok=True)
        if (folder/'summary.json').is_file() and (folder/'ppo.zip').is_file() and (folder/'actor.pt').is_file():
            saved=json.loads((folder/'summary.json').read_text())
            assert saved['actor_sha256']==sha(folder/'actor.pt') and saved['model_sha256']==sha(folder/'ppo.zip')
            print('PPO already complete:',saved['evaluation']['mean'],flush=True); return saved
        config=dict(learning_rate=3e-4,n_steps=2048,batch_size=64,n_epochs=4,gamma=.99,
                    gae_lambda=.95,clip_range=.2,ent_coef=0.,vf_coef=.5,max_grad_norm=.5,seed=42)
        model=PPO('MlpPolicy',env,**config,device='cpu',verbose=0,
            policy_kwargs=dict(net_arch=dict(pi=[64],vf=[64]),activation_fn=nn.ReLU))
        class Progress(BaseCallback):
            def _on_step(self):
                if self.num_timesteps%50000==0:
                    print(f'PPO {self.num_timesteps}/{STEPS} steps',flush=True)
                return True
        start=time.monotonic()
        model.learn(total_timesteps=STEPS,callback=Progress())
        elapsed=time.monotonic()-start
        model.save(str(folder/'ppo'))
        # Explicitly export the actor, preserving PPO's learned Gaussian std.
        model=PPO.load(str(folder/'ppo.zip'),device='cpu')
        p=model.policy
        actor=nn.Sequential(nn.Linear(17,64),nn.ReLU(),nn.Linear(64,6))
        actor[0].load_state_dict(p.mlp_extractor.policy_net[0].state_dict())
        actor[2].load_state_dict(p.action_net.state_dict())
        log_std=p.log_std.detach().cpu().clone()
        # Verify exported mean against SB3's own mean on a real observation.
        obs,_=env.reset(seed=42)
        with torch.no_grad():
            obs_t=torch.as_tensor(obs,dtype=torch.float32)
            expected=p.get_distribution(obs_t.unsqueeze(0)).distribution.mean.squeeze(0)
            assert torch.allclose(actor(obs_t),expected,atol=1e-5)
        torch.save({'actor':actor.state_dict(),'log_std':log_std},folder/'actor.pt')
        ev=evaluate_actor(actor,log_std)
        summary=dict(environment=ENV,config=config,requested_steps=STEPS,actual_steps=model.num_timesteps,
            training_seconds=elapsed, spec=spec, prompt_sha256=sha(ROOT/'task/prompt.txt'),
            actor_sha256=sha(folder/'actor.pt'),model_sha256=sha(folder/'ppo.zip'),evaluation=ev)
        save(folder/'summary.json',summary); volume.commit()
        print('PPO COMPLETE | mean=',ev['mean'],'std=',ev['std'],'seconds=',elapsed,flush=True)
        return summary
    finally: env.close()


def unique(pairs):
    result={}
    for k,v in pairs:
        if k in result: raise ValueError('Duplicate key '+k)
        result[k]=v
    return result



def parse_weight_response(text):
    import re
    text = text.strip().lstrip("\ufeff").strip()

    try:
        return json.loads(text, object_pairs_hook=unique)
    except json.JSONDecodeError:
        pass

    # Remove copy/paste formatting artifacts only.
    lines = []
    for line in text.splitlines():
        line = re.sub(r"\\+[ \t]*$", "", line)
        line = re.sub(
            r"\\*&(?:#x20|#32|nbsp);",
            " ",
            line,
            flags=re.IGNORECASE
        )
        lines.append(line)

    text = "\n".join(lines).strip()

    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1])

    return json.loads(text, object_pairs_hook=unique)


@APP.function(image=image,cpu=2,memory=4096,timeout=1800,volumes={'/wsp':volume})
def evaluate(response: str, model_label: str):
    import torch
    assert model_label.strip(), 'Missing model label'
    env,spec=setup(); env.close()
    folder=ROOT/'generated'; folder.mkdir(parents=True,exist_ok=True)
    path=folder/'response.txt'
    if path.exists(): assert path.read_bytes()==response.encode('utf-8'), 'Refusing to replace one-shot response'
    else: path.write_text(response,encoding='utf-8')
    volume.commit()
    baseline=ROOT/'ppo/summary.json'
    assert baseline.is_file(), 'PPO not complete yet; rerun this same command later'
    b=json.loads(baseline.read_text()); assert b['spec']==spec
    assert b['prompt_sha256']==sha(ROOT/'task/prompt.txt')
    text=response.strip().lstrip('\ufeff').strip()
    if text.startswith('```') and text.endswith('```'):
        lines=text.splitlines(); assert lines[0].strip().lower() in ('```json','```') and lines[-1].strip()=='```'
        text='\n'.join(lines[1:-1])
    try:
        weights=parse_weight_response(text)
        actor,log_std,tensors=build(spec,weights)
        save(folder/'weights.json',weights)
        torch.save(tensors,folder/'generated.pt')
        ev=evaluate_actor(actor,log_std); m,p=ev['mean'],b['evaluation']['mean']
        row=dict(environment=ENV,status='ok',model_label=model_label,ppo_mean=p,generated_mean=m,
            ppo_std=b['evaluation']['std'],generated_std=ev['std'],winner='LLM' if m>p else 'PPO' if m<p else 'Tie',
            evaluation=ev,ppo_evaluation=b['evaluation'],prompt_sha256=b['prompt_sha256'],response_sha256=sha(path))
    except Exception as exc:
        row=dict(environment=ENV,status='invalid',model_label=model_label,error=f'{type(exc).__name__}: {exc}',
            ppo_mean=b['evaluation']['mean'],response_sha256=sha(path),prompt_sha256=b['prompt_sha256'])
    save(folder/'summary.json',row); volume.commit()
    print('SIXTH RESULT:',json.dumps({k:v for k,v in row.items() if k not in ('evaluation','ppo_evaluation')}),flush=True)
    return row
