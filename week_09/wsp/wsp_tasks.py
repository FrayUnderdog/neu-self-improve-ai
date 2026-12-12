"""Small, fixed train/evaluation task sets for weight-space programming.
The outer model emits weights; the inner policy is never optimized.
"""
import json
from collections import deque
from pathlib import Path
import torch
import torch.nn.functional as F

# Each digit is one numeric weight; row-major action-by-feature matrix.
DIGITS = '01234'
WEIGHT_VALUES = [-2.0, -1.0, 0.0, 1.0, 2.0]
TRAIN_SEEDS = list(range(20000, 20008))
EVAL_SEEDS = list(range(30000, 30016))
TRAIN = [
    dict(id='train-cart-0', family='cartpole', gravity=9.8, force_mag=10.0),
    dict(id='train-lake-0', family='lake', desc=['SFF','FHF','FFG']),
    dict(id='train-cart-1', family='cartpole', gravity=8.0, force_mag=10.0),
    dict(id='train-lake-1', family='lake', desc=['SFH','FFF','HFG']),
    dict(id='train-cart-2', family='cartpole', gravity=11.0, force_mag=12.0),
    dict(id='train-lake-2', family='lake', desc=['SFFF','FHFH','FFFF','HFFG']),
    dict(id='train-cart-3', family='cartpole', gravity=10.5, force_mag=8.0),
    dict(id='train-lake-3', family='lake', desc=['SFFF','FFHF','HFFF','FFHG']),
]
EVAL = [
    dict(id='eval-cart-0', family='cartpole', gravity=9.0, force_mag=9.0),
    dict(id='eval-lake-0', family='lake', desc=['SHF','FFF','FHG']),
    dict(id='eval-cart-1', family='cartpole', gravity=12.0, force_mag=10.0),
    dict(id='eval-lake-1', family='lake', desc=['SFFF','HFFF','FFHH','FFFG']),
]


def shape(task):
    return (2, 4) if task['family']=='cartpole' else (4, sum(map(len,task['desc'])))


def prompt(task):
    a,d=shape(task)
    if task['family']=='cartpole':
        rules=(f"Gymnasium CartPole-v1. Gravity={task['gravity']} m/s^2, force magnitude={task['force_mag']} N. "
               "State vector: cart position, cart velocity, pole angle (radians), pole angular velocity. "
               "Action 0 pushes left; 1 pushes right. Balance upright and stay in bounds; reward +1 per step, maximum 500. "
               "Use raw state without normalization.")
    else:
        rules=("Gymnasium FrozenLake-v1, deterministic, at most 100 steps. Map rows: " + '/'.join(task['desc']) +
               ". S=start, F=safe, H=terminal hole, G=goal. State is one-hot row-major cell index. "
               "Actions 0=left,1=down,2=right,3=up. Goal reward 1, otherwise 0; walls keep position unchanged.")
    return (rules+f" Build a new zero-bias linear neural policy logits=W @ state, shape [{a},{d}]. "
            "Actions are sampled from softmax(logits). Design its weights from scratch; do not train the inner policy. "
            f"Output exactly {a*d} digits, in row-major order (all features of action 0 first). "
            "Each digit encodes a numeric weight: 0=-2, 1=-1, 2=0, 3=1, 4=2. "
            "No explanation, punctuation or other text. Output the weight digits now:")


def decode_weights(task,digits):
    a,d=shape(task)
    assert len(digits)==a*d and all(c in DIGITS for c in digits), 'Invalid weight sequence'
    return torch.tensor([WEIGHT_VALUES[int(c)] for c in digits],dtype=torch.float32).reshape(a,d)


def build_policy(task,digits):
    a,d=shape(task)
    w=decode_weights(task,digits)
    net=torch.nn.Linear(d,a,bias=False)
    with torch.no_grad():
        net.weight.copy_(w)
    net.requires_grad_(False)
    return net.eval()


@torch.no_grad()
def evaluate(task,digits,seeds):
    import gymnasium as gym
    net=build_policy(task,digits)
    lake=task['family']=='lake'
    if lake:
        env=gym.make('FrozenLake-v1',desc=task['desc'],is_slippery=False,max_episode_steps=100)
    else:
        env=gym.make('CartPole-v1',max_episode_steps=500)
        env.unwrapped.gravity=task['gravity']
        env.unwrapped.force_mag=task['force_mag']
    returns=[]
    try:
        for seed in seeds:
            rng=torch.Generator(device='cpu').manual_seed(seed)
            obs,_=env.reset(seed=seed)
            total=0.0
            while True:
                x=F.one_hot(torch.tensor(int(obs)),num_classes=shape(task)[1]).float() if lake else torch.as_tensor(obs,dtype=torch.float32)
                action=int(torch.multinomial(net(x).softmax(-1),1,generator=rng).item())
                obs,r,terminated,truncated,_=env.step(action)
                total+=float(r)
                if terminated or truncated: break
            returns.append(total)
    finally:
        env.close()
    mean=sum(returns)/len(returns)
    return dict(mean_return=mean,reward=mean/(1.0 if lake else 500.0),episode_returns=returns)


def reachable(desc):
    h,w=len(desc),len(desc[0]); q=deque([(0,0)]); seen={(0,0)}
    while q:
        r,c=q.popleft()
        if desc[r][c]=='G': return True
        for dr,dc in [(0,1),(1,0),(0,-1),(-1,0)]:
            x,y=r+dr,c+dc
            if 0<=x<h and 0<=y<w and desc[x][y]!='H' and (x,y) not in seen:
                seen.add((x,y)); q.append((x,y))
    return False


def validate_tasks():
    ids=[t['id'] for t in TRAIN+EVAL]; assert len(ids)==len(set(ids))
    signatures=[json.dumps({k:v for k,v in t.items() if k!='id'},sort_keys=True) for t in TRAIN+EVAL]
    assert len(signatures)==len(set(signatures))
    assert not set(TRAIN_SEEDS)&set(EVAL_SEEDS)
    for t in TRAIN+EVAL:
        if t['family']=='lake':
            assert reachable(t['desc']),t
        a,d=shape(t)
        assert decode_weights(t,'2'*(a*d)).count_nonzero()==0


def smoke():
    validate_tasks()
    for t in TRAIN+EVAL:
        a,d=shape(t)
        result=evaluate(t,'2'*(a*d),[123])
        assert 0<=result['reward']<=1
    print('WSP ENVIRONMENT SMOKE PASSED: all 12 tasks',flush=True)


def save_dataset(root):
    validate_tasks()
    for name,rows in [('train',TRAIN),('eval',EVAL)]:
        (root/f'{name}_tasks.jsonl').write_text(''.join(json.dumps(dict(**t,prompt=prompt(t),weight_shape=shape(t)))+'\n' for t in rows))
