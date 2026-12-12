#!/usr/bin/env python3
"""Collect completed Week 9 results and build an English README draft + SVG figures.
No training, no inference, no git operations. Python standard library only.
"""
import csv
import json
import math
import re
import shutil
import subprocess
from collections import Counter
from html import escape
from pathlib import Path

ROOT = Path.cwd()
R = ROOT / 'results'
OUT = R / 'final-report'
MODAL = ROOT.parent / 'week_08/.venv/bin/modal'
assert ROOT.name == 'week_09' and (ROOT / 'modal_wsp_trainer.py').is_file(), 'Run from week_09'
OUT.mkdir(parents=True, exist_ok=True)


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def fetch(volume, remote, dest):
    if not dest.is_file() or not dest.stat().st_size:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise RuntimeError(f'Empty existing file: {dest}; move it aside before retrying')
        subprocess.run([str(MODAL), 'volume', 'get', volume, remote, str(dest)], check=True)
    return read(dest)


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |'] + ['| '+' | '.join(map(str,r))+' |' for r in rows])


def write_csv(name, headers, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(headers); w.writerows(rows)


def bars(name, title, labels, series, note, ymax=100):
    # Values in [0, ymax]; deliberately no cross-environment raw-return aggregation.
    w, h = 920, 460
    x0, x1, y0, y1 = 78, 895, 350, 100
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">', '<rect width="100%" height="100%" fill="white"/>']
    def text(x,y,t,size=15,anchor='start',color='#27364a',bold=False):
        s.append(f'<text x="{x}" y="{y}" font-family="Arial,sans-serif" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{"bold" if bold else "normal"}">{escape(str(t))}</text>')
    text(32,40,title,24,bold=True)
    colors=['#376d9e','#139684','#9b6b30']
    for i,(key,vals) in enumerate(series):
        s.append(f'<rect x="{80+i*250}" y="62" width="13" height="13" fill="{colors[i]}"/>'); text(100+i*250,74,key,13)
        assert len(vals)==len(labels) and all(0<=v<=ymax for v in vals)
    for val in range(0,101,20):
        y=y0-(y0-y1)*val/100
        s.append(f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="#dce3eb"/>'); text(x0-10,y+5,f'{val*ymax/100:g}',13,'end')
    group=(x1-x0)/len(labels); bw=min(70, group/(len(series)+1))
    for j,label in enumerate(labels):
        cx=x0+group*(j+.5)
        text(cx,375,label,13,'middle')
        for i,(_,vals) in enumerate(series):
            v=vals[j]; bh=(y0-y1)*v/ymax; x=cx+(i-len(series)/2)*bw; y=y0-bh
            s.append(f'<rect x="{x}" y="{y}" width="{bw-3}" height="{bh}" fill="{colors[i]}"/>')
            text(x+(bw-3)/2,y-6,f'{v:.1f}',12,'middle')
    text(32,428,note,13)
    (OUT/name).write_text('\n'.join(s+['</svg>']), encoding='utf-8')


def reward_plot(history):
    rewards=[float(r['reward']) for r in history]; n=len(rewards)
    assert n==50 and all(0<=x<=1 for x in rewards)
    ma=[sum(rewards[max(0,i-9):i+1])/min(10,i+1) for i in range(n)]
    def coords(seq):
        return ' '.join(f'{68+i*810/(n-1):.2f},{340-260*v:.2f}' for i,v in enumerate(seq))
    s=['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="410" viewBox="0 0 920 410">','<rect width="920" height="410" fill="white"/>','<g font-family="Arial,sans-serif" fill="#27364a">','<text x="30" y="35" font-size="24" font-weight="bold">Part 2: training reward by group</text>','<text x="68" y="61" font-size="14">Gray: group mean  |  Teal: trailing 10-group mean</text>']
    for i in range(6):
        v=i/5; y=340-260*v
        s.append(f'<line x1="68" x2="878" y1="{y}" y2="{y}" stroke="#dce3eb"/><text x="58" y="{y+5}" text-anchor="end" font-size="13">{v:.1f}</text>')
    for i in [0,9,19,29,39,49]:
        s.append(f'<text x="{68+i*810/49}" y="365" text-anchor="middle" font-size="13">{i+1}</text>')
    s.extend([f'<polyline points="{coords(rewards)}" fill="none" stroke="#a0acb9" stroke-width="1.5"/>',f'<polyline points="{coords(ma)}" fill="none" stroke="#139684" stroke-width="3"/>','<text x="460" y="394" text-anchor="middle" font-size="13">Training group (different questions)</text>','</g></svg>'])
    (OUT/'part2_training_reward.svg').write_text('\n'.join(s),encoding='utf-8')

# Part 2: verify all 600 predictions against original summaries.
p2root=R/'part2/verified-final'
p2={r['method']:r for r in read(p2root/'comparison.json')}
methods=['direct','base','part1','part2']; names=['Direct Qwen','AgentFlow Base','Part 1 Adapter','Part 2 Adapter']
assert set(p2)==set(methods)
records={}
for m in methods:
    data=[json.loads(s) for s in (p2root/f'{m}-predictions.jsonl').read_text().splitlines() if s.strip()]
    assert len(data)==p2[m]['total']==150 and sum(x['exact_match'] for x in data)==p2[m]['correct']
    records[m]={x['id']:x for x in data}; assert len(records[m])==150
    assert records[m].keys()==records['direct'].keys()
    assert all(records[m][k]['answers']==records['direct'][k]['answers'] for k in records[m])
truth=Counter(r['answers'][0] for r in records['direct'].values()); majority=max(truth.values())/150
paired={}
for m in methods:
    base=records['base']; other=records[m]
    paired[m]={'improved':sum(not base[k]['exact_match'] and other[k]['exact_match'] for k in base), 'regressed':sum(base[k]['exact_match'] and not other[k]['exact_match'] for k in base)}
train=read(R/'part2/train-50-summary.json'); assert train['steps']==50
hist=train['history']; assert len(hist)==50
reward_plot(hist)
first=sum(r['reward'] for r in hist[:10])/10; rest=sum(r['reward'] for r in hist[10:])/40
p2headers=['Method','Easy (%)','Medium (%)','Hard (%)','Overall (%)','Correct','Valid labels (%)']
p2rows=[[name,*[f'{100*p2[m]["by_difficulty"][d]["accuracy"]:.2f}' for d in ['easy','medium','hard']],f'{100*p2[m]["accuracy"]:.2f}',p2[m]['correct'],f'{100*p2[m]["valid_label_rate"]:.2f}'] for m,name in zip(methods,names)]
write_csv('part2_comparison.csv',p2headers,p2rows)
bars('part2_accuracy.svg','Part 2: Enigmata test accuracy (%)',['Direct','AgentFlow','Part 1 LoRA','Part 2 LoRA','Majority'],[('Accuracy',[100*p2[m]['accuracy'] for m in methods]+[100*majority])],'150 held-out questions; majority baseline is descriptive, not a trained model.')
save('part2_diagnostics.json',dict(ground_truth=dict(truth),majority_baseline=majority,paired_vs_base=paired,first_10_reward=first,last_40_reward=rest,training=train))

# Part 3: retrieve exact completed files only (no directory download).
wsp='leo-info7375-week09-wsp'
five=fetch(wsp,'/weight-eval/comparison.json',OUT/'five_environment_raw.json')
six=fetch(wsp,'/sixth-halfcheetah/generated/summary.json',OUT/'sixth_environment_raw.json')
assert len(five)==5 and {r['environment'] for r in five}=={'CartPole-v1','Acrobot-v1','FrozenLake-v1','CliffWalking-v1','Blackjack-v1'}
all_envs=five+[six]; assert all(r['status']=='ok' for r in all_envs)
assert len({r['model_label'] for r in all_envs})==1
model_label=six['model_label']; assert model_label
for r in all_envs:
    assert all(math.isfinite(r[k]) for k in ['ppo_mean','generated_mean','ppo_std','generated_std'])
    p,g=r['ppo_mean'],r['generated_mean']; assert r['winner']==('LLM' if g>p else 'PPO' if p>g else 'Tie')
wheaders=['Environment','PPO mean','PPO std','Generated mean','Generated std','Winner']
wrows=[[r['environment'],f'{r["ppo_mean"]:.4f}',f'{r["ppo_std"]:.4f}',f'{r["generated_mean"]:.4f}',f'{r["generated_std"]:.4f}',r['winner']] for r in all_envs]
write_csv('wsp_comparison.csv',wheaders,wrows)
trainer=read(R/'part3/trainer/summary.json'); h=trainer['history'][0]
assert trainer['steps']==1 and trainer['optimizer_updates']==2 and trainer['parameters_updated'] and h['max_lora_change']>0 and h['max_critic_change']>0
before=trainer['eval_before']['mean_normalized_reward']; after=trainer['eval_after']['mean_normalized_reward']
bars('wsp_heldout_reward.svg','WSP trainer: held-out normalized reward (%)',['CartPole 0','FrozenLake 0','CartPole 1','FrozenLake 1'],[('Before',[100*r['reward'] for r in trainer['eval_before']['tasks']]),('After',[100*r['reward'] for r in trainer['eval_after']['tasks']])],'One PPO step; the greedy weight sequences did not change.')

# Extra credit: parse the actual local log, preserve author record if available.
extra=R/'extra_credit'; log=(extra/'scan_reproduction.log').read_text(); commit=(extra/'weightcode_commit.txt').read_text().strip()
new=re.search(r"new commands with 'jump'\s*\(2,568\)\s+([\d.]+)%\s+([\d.]+)%",log)
old=re.search(r'old commands\s*\(1,000\)\s+([\d.]+)%\s+([\d.]+)%',log)
changed=re.search(r'Weights changed:\s*([\d,]+) of ([\d,]+)',log)
assert new and old and changed and 'Rebuilt network identical to the published one: yes' in log and 'reproduced exactly' in log
nb,na=map(float,new.groups()); ob,oa=map(float,old.groups()); count,total=[int(v.replace(',','')) for v in changed.groups()]
scan=dict(new_before=nb,new_after=na,old_before=ob,old_after=oa,weights_changed=count,total_weights=total,identical_network=True,source_commit=commit)
record=re.search(r'^Record: (.+)$',log,re.M)
if record:
    path=ROOT.parent.parent/'WeightCode'/record.group(1).strip()
    if path.is_file():
        shutil.copyfile(path,OUT/'scan_author_result.json'); scan['author_record_copied']=True
    else: scan['author_record_copied']=False; print('NOTE: Original SCAN result.json not found; using saved log.')
save('scan_summary.json',scan)
bars('scan_accuracy.svg','WeightCode SCAN CPU reproduction (%)',['New commands','Old commands'],[('Before',[nb,ob]),('After',[na,oa])],f'{count} of {total:,} weights modified; published checkpoint matched.')

# Part 1 values were previously reported by the user; explicitly label them as such.
# Do not fabricate raw data or silently substitute the literature results.
p1rows=[['Direct Qwen','12.0','8.0','10/125'],['AgentFlow','58.4','25.6','32/125'],['Flow-GRPO','69.6','24.8','31/125']]
readme=f'''# INFO7375 Final Project: AgentFlow and Weight-Space Programming

## Scope

This project implements small-budget AgentFlow/Flow-GRPO experiments, a transfer study on Enigmata, one-shot weight-space programming, and a token-level PPO trainer for generating neural-network weights. The experiments were executed on Modal CPU/A100 containers except for the local CPU WeightCode reproduction.

## Part 1 — AgentFlow replication

{table(['Method','Paper EM (%)','Our EM (%)','Correct'],p1rows)}

The table summarizes the recorded Bamboogle evaluation results and the published AgentFlow results. The adapted implementation uses Qwen2.5-7B-Instruct, four roles, Wikipedia retrieval, a shared backbone and planner-only LoRA. Training used 50 groups of four rollouts. There were 10 mixed-reward groups and 20 optimizer updates. This was a small-budget adaptation, not an exact reproduction of the paper's search stack, training scale, or scores. The trained adapter did not improve over our AgentFlow baseline. The exact model revision was not recorded for the original AgentFlow baseline evaluation; subsequent Flow-GRPO training used a pinned model revision.

## Part 2 — Generalization to logical reasoning

Dataset: Enigmata Knights and Knaves (2025 release), three-way strict label accuracy. The cleaned train/validation/test sizes are 500/100/150. 950 overlapping training records and 3 duplicate questions were removed; exact-question and normalized-scenario overlap checks were zero. The benchmark release is from 2025; some underlying puzzles may be older.

{table(p2headers,p2rows)}

Majority-class accuracy: {majority:.2%}. Ground truth: {dict(truth)}. AgentFlow improves over direct inference by {(p2['base']['accuracy']-p2['direct']['accuracy'])*100:.2f} percentage points. Neither adapter improves over AgentFlow Base; neither establishes positive transfer. Part 2 vs Base: {paired['part2']['improved']} corrected and {paired['part2']['regressed']} regressed predictions. None of the four methods exceeds the descriptive majority baseline.

Training used {train['steps']} groups, {train['total_rollouts']} rollouts, {train['mixed_reward_groups']} mixed-reward groups and {train['optimizer_updates']} optimizer updates. First 10 vs remaining 40 group mean rewards: {first:.2%} vs {rest:.2%}. Different questions were sampled, so this does not establish causal improvement.

![Part 2 test accuracy](part2_accuracy.svg)

![Part 2 reward history](part2_training_reward.svg)

## Part 3 — One-shot weight generation

The generator is **{model_label}**, not Astra. This is a substitute-model experiment, pending instructor acceptance. The first five tasks shared one independent chat without PPO scores or evaluation feedback; manual chat model identity and absence of tool use are not independently verified. The sixth environment was selected based on a peer presentation and evaluated independently. PPO and generated policies were evaluated using matched seeds within each environment; scores are not comparable across environments. The first five PPO baselines used one training seed and limited episode budgets. HalfCheetah used continuous-action PPO (Stable-Baselines3), 500,000 requested timesteps, and its own matched actor architecture. Generated weights were parsed as numeric sparse tensors, not executed as arbitrary code. Formatting-only recovery preserved the original generated weight values.

{table(wheaders,wrows)}

LLM wins on five original tasks; PPO wins on HalfCheetah. This identifies a counterexample under our protocol, not a universal advantage of either method.

### Token-level PPO trainer

Qwen2.5-7B-Instruct + rank-8 LoRA, separate value head, clipped PPO and GAE. The inner policy is built from scratch from constrained digits (five quantized weight values) and receives no gradient updates. Actual game returns provide terminal rewards. Eight training and four held-out tasks were designed; two training tasks were used in the single-step smoke run. Four generated weight sequences, two optimizer updates, and nonzero actor/critic parameter changes were observed. The four evaluation tasks use distinct game configurations and 16 evaluation seeds each.

- Max LoRA change: {h['max_lora_change']:.8g}; max critic change: {h['max_critic_change']:.8g}.
- Held-out normalized reward: {before:.8f} before and {after:.8f} after.
- The one-step experiment verifies the training loop, not a performance gain.

![WSP held-out reward](wsp_heldout_reward.svg)

## Extra credit — WeightCode SCAN

Official repository: https://github.com/Gen-Verse/WeightCode (commit `{commit}`). We reran the published program on CPU, without using an LLM to regenerate the program. The official evaluator reported {nb:.1f}% -> {na:.1f}% for 2,568 new commands and {ob:.1f}% -> {oa:.1f}% for 1,000 old commands. {count} of {total:,} weights ({count/total*100:.5f}%) changed. The rebuilt network matched the published network hash. This is reproduction of the released program, not independent discovery of a weight program.

![SCAN results](scan_accuracy.svg)

## Reproduction entry points

Run from `week_09` with the course Modal workspace and dependencies configured. Use new run names/volumes for new experiments rather than overwriting original checkpoints. These are source entry points; review the scripts' CLI and configuration before rerunning.

- `modal_app.py`: Part 1 AgentFlow evaluation and Flow-GRPO training.
- `modal_part2.py`: `train_logic`, `evaluate_logic`.
- `modal_wsp.py`: `baseline`, `evaluate_weights` (requires saved generated responses).
- `modal_sixth.py`: `train`, `evaluate` (requires saved sixth response).
- `modal_wsp_trainer.py`: `check`, `train`.
- WeightCode repository: `uv sync --locked` and `uv run weightcode reproduce scan`.
- `finalize_week09.py`: collect and verify saved results, build figures and the experiment report (no GPU).

## Experimental scope and reproducibility

The experiments use small samples, single training seeds, finite training budgets, a simplified search/tool stack, and strict answer matching. Training reward improvements do not imply test performance improvements. Part 3 uses a substitute frontier model and a quantized linear inner policy for the trainer; its results should not be labeled an exact Astra replication. The SCAN result uses the authors' released program. Checkpoints and full audit logs are retained in course Modal volumes and local results. No claim is made about instructor acceptance or extra-credit points.
'''
(OUT/'README.final-draft.md').write_text(readme,encoding='utf-8')
save('final_summary.json',dict(part2={m:p2[m]['accuracy'] for m in methods},majority=majority,wsp=[{k:r[k] for k in ['environment','ppo_mean','generated_mean','winner','model_label']} for r in all_envs],trainer=dict(steps=trainer['steps'],updates=trainer['optimizer_updates'],eval_before=before,eval_after=after),scan=scan))
print('\nFINAL REPORT READY:',OUT)
for p in sorted(OUT.iterdir()):
    print(p.name, p.stat().st_size, 'bytes')
print('No training launched; no existing project README or git state modified.')
