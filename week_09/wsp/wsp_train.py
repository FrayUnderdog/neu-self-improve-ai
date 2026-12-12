"""Token-level clipped PPO for a constrained numeric weight generator.
GAE and clipped actor/value loss adapted from Week 8 Search-R1 PPO.
No TRL and no gradient through the generated game policy.
"""
import json
import random
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from wsp_tasks import TRAIN,EVAL,TRAIN_SEEDS,EVAL_SEEDS,DIGITS,shape,prompt,evaluate,save_dataset,smoke

MODEL='Qwen/Qwen2.5-7B-Instruct'
REV='a09a35458c702b33eeacc393d103063234e8bc28'
GAMMA=1.0
LAMBDA=.95
CLIP=.2
BETA=.001
EPOCHS=2
ACTOR_LR=2e-5
CRITIC_LR=1e-4


def gae(reward,values):
    """One terminal game reward, zero intermediate rewards, no bootstrap at EOS."""
    v=values.detach().float().cpu(); a=torch.zeros_like(v)
    next_v=0.; carry=0.
    for t in reversed(range(len(v))):
        delta=(reward if t==len(v)-1 else 0.)+GAMMA*next_v-float(v[t])
        carry=delta+GAMMA*LAMBDA*carry
        a[t]=carry; next_v=float(v[t])
    return a.to(values.device),(a+v).to(values.device)


def loss_terms(new,old,values,old_values,adv,returns,ref_dist,dist):
    ratio=(new-old).clamp(-20,20).exp()
    actor=-torch.minimum(ratio*adv,ratio.clamp(1-CLIP,1+CLIP)*adv).mean()
    clipped=old_values+(values-old_values).clamp(-CLIP,CLIP)
    value=.5*torch.maximum((values-returns).square(),(clipped-returns).square()).mean()
    # Exact KL over the five allowed digit actions, rather than full vocabulary.
    kl=(dist.exp()*(dist-ref_dist)).sum(-1).mean()
    return actor+.5*value+BETA*kl,actor,value,kl,((ratio.detach()-1).abs()>CLIP).float().mean()


def math_smoke():
    v=torch.zeros(3)
    a,r=gae(1.,v)
    assert torch.allclose(a,torch.tensor([.95**2,.95,1.]))
    assert torch.equal(a,r)
    logits=nn.Parameter(torch.zeros(3,5)); critic=nn.Parameter(torch.zeros(3))
    old_dist=logits.detach().log_softmax(-1); old=old_dist[:,0]
    opt=torch.optim.SGD([logits,critic],lr=.1)
    dist=logits.log_softmax(-1)
    loss,*_=loss_terms(dist[:,0],old,critic,v,a,r,old_dist,dist)
    loss.backward(); opt.step()
    assert logits[:,0].min()>0 and critic.min()>0
    print('PPO MATH SMOKE PASSED',flush=True)


def save(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(path)


def generate(policy,tokenizer,allowed,task,sample):
    from transformers import GenerationConfig
    text=tokenizer.apply_chat_template([{'role':'user','content':prompt(task)}],tokenize=False,add_generation_prompt=True)
    ids=tokenizer(text,add_special_tokens=False,return_tensors='pt').input_ids.to('cuda')
    a,d=shape(task); n=a*d
    # Exactly one sampled digit token per matrix element. No rejection or reward leakage.
    cfg=GenerationConfig(max_new_tokens=n,min_new_tokens=n,do_sample=sample,
                         temperature=1.,top_p=1.,top_k=0,
                         pad_token_id=tokenizer.pad_token_id,eos_token_id=None,
                         bos_token_id=tokenizer.bos_token_id,use_cache=True)
    with torch.no_grad():
        out=policy.generate(input_ids=ids,attention_mask=torch.ones_like(ids),generation_config=cfg,
                            prefix_allowed_tokens_fn=lambda batch_id,input_ids: allowed)
    actions=out[0,ids.shape[1]:].tolist()
    assert len(actions)==n and all(x in allowed for x in actions)
    digits=''.join(DIGITS[allowed.index(x)] for x in actions)
    return dict(task_id=task['id'],prompt_ids=ids[0].tolist(),completion_ids=actions,digits=digits)


def score(policy,critic,allowed,row,need_values=True):
    seq=torch.tensor([row['prompt_ids']+row['completion_ids']],device='cuda')
    n=len(row['completion_ids'])
    # Only the n generated positions are actions; causal prediction uses t-1.
    out=policy(input_ids=seq,attention_mask=torch.ones_like(seq),use_cache=False,
               output_hidden_states=need_values,return_dict=True,logits_to_keep=n+1)
    logits=out.logits[0,:-1][:,allowed].float()
    assert logits.shape==(n,len(allowed))
    dist=logits.log_softmax(-1)
    target=torch.tensor([allowed.index(x) for x in row['completion_ids']],device='cuda')
    logp=dist.gather(1,target[:,None]).squeeze(1)
    values=critic(out.hidden_states[-1][0,-n-1:-1].float()).squeeze(-1) if need_values else None
    return logp,values,dist


def eval_set(policy,tok,allowed):
    policy.eval(); records=[]
    for task in EVAL:
        row=generate(policy,tok,allowed,task,False)
        result=evaluate(task,row['digits'],EVAL_SEEDS)
        records.append(dict(task_id=task['id'],digits=row['digits'],**result))
    return dict(mean_normalized_reward=sum(r['reward'] for r in records)/len(records),tasks=records)


def train(steps,root,commit):
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import LoraConfig,get_peft_model
    assert 1<=steps<=100
    torch.set_num_threads(1)
    smoke(); math_smoke()
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    if (root/'checkpoint-0001').exists(): raise RuntimeError('Existing checkpoint; choose a new --run-name')
    save_dataset(root)
    config=dict(model=MODEL,model_revision=REV,seed=42,steps=steps,train_tasks=len(TRAIN),eval_tasks=len(EVAL),
                train_seeds=TRAIN_SEEDS,eval_seeds=EVAL_SEEDS,rollouts_per_task=2,tasks_per_step=2,
                actor_lr=ACTOR_LR,critic_lr=CRITIC_LR,epochs=EPOCHS,gamma=GAMMA,gae_lambda=LAMBDA,clip=CLIP,kl_coef=BETA,
                lora_rank=8,alphabet=DIGITS,weight_values=[-2,-1,0,1,2],reward='mean game return / max return')
    save(root/'config.json',config); commit()
    random.seed(42); torch.manual_seed(42)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    tokens=[tok.encode(c,add_special_tokens=False) for c in DIGITS]
    assert all(len(x)==1 for x in tokens),tokens
    allowed=[x[0] for x in tokens]; assert len(set(allowed))==5
    assert all(tok.decode([x])==c for c,x in zip(DIGITS,allowed))
    base=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda')
    assert float(getattr(base.config,'attention_dropout',0.))==0.
    policy=get_peft_model(base,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,target_modules=['q_proj','k_proj','v_proj','o_proj'],task_type='CAUSAL_LM'))
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    policy.print_trainable_parameters()
    critic=nn.Linear(policy.config.hidden_size,1,dtype=torch.float32).to('cuda')
    nn.init.zeros_(critic.weight); nn.init.zeros_(critic.bias)
    actor_params=[p for p in policy.parameters() if p.requires_grad]
    assert actor_params and all('lora_' in n for n,p in policy.named_parameters() if p.requires_grad)
    params=actor_params+list(critic.parameters())
    opt=torch.optim.AdamW([{'params':actor_params,'lr':ACTOR_LR},{'params':critic.parameters(),'lr':CRITIC_LR}],weight_decay=0.)
    torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
    before_eval=eval_set(policy,tok,allowed)
    save(root/'eval_before.json',before_eval); commit()
    print('EVAL BEFORE',json.dumps(before_eval),flush=True)
    history=[]; updates=0
    for step in range(steps):
        t0=time.perf_counter(); policy.eval(); batch=[]; audit=[]
        selected=TRAIN[(2*step)%len(TRAIN):(2*step)%len(TRAIN)+2]
        for task in selected:
            for _ in range(2):
                row=generate(policy,tok,allowed,task,True)
                result=evaluate(task,row['digits'],TRAIN_SEEDS)
                with torch.no_grad():
                    old,oldv,_=score(policy,critic,allowed,row)
                    with policy.disable_adapter():
                        _,_,ref=score(policy,critic,allowed,row,False)
                    adv,ret=gae(result['reward'],oldv)
                batch.append((row,old.detach(),oldv.detach(),ref.detach(),adv.detach(),ret.detach()))
                audit.append(dict(**row,**result))
                print('ROLLOUT',task['id'],'digits='+row['digits'],'reward='+str(result['reward']),flush=True)
        save(root/f'rollouts-{step+1:04d}.json',audit); commit()
        actor_before={n:p.detach().cpu().clone() for n,p in policy.named_parameters() if p.requires_grad and 'lora_B' in n}
        critic_before={n:p.detach().cpu().clone() for n,p in critic.named_parameters()}
        assert actor_before
        stats=[]; policy.train()
        for _ in range(EPOCHS):
            opt.zero_grad(set_to_none=True); accum=[0.]*5
            for row,old,oldv,ref,adv,ret in batch:
                new,v,dist=score(policy,critic,allowed,row)
                terms=loss_terms(new,old,v,oldv,adv,ret,ref,dist)
                loss=terms[0]/len(batch); assert torch.isfinite(loss)
                loss.backward()
                for i,x in enumerate(terms): accum[i]+=float(x.detach())/len(batch)
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step(); updates+=1
            stats.append(dict(loss=accum[0],actor_loss=accum[1],value_loss=accum[2],reference_kl=accum[3],clip_fraction=accum[4],grad_norm=float(norm)))
        actor_change=max((p.detach().cpu()-actor_before[n]).abs().max().item() for n,p in policy.named_parameters() if n in actor_before)
        critic_change=max((p.detach().cpu()-critic_before[n]).abs().max().item() for n,p in critic.named_parameters())
        assert actor_change>0 and critic_change>0,'No real actor/critic update'
        record=dict(step=step+1,rollouts=len(batch),model_tokens=sum(len(x[0]['completion_ids']) for x in batch),
                    mean_reward=sum(r['reward'] for r in audit)/len(audit),rewards=[r['reward'] for r in audit],
                    optimizer_updates=updates,max_lora_change=actor_change,max_critic_change=critic_change,
                    epoch_metrics=stats,seconds=time.perf_counter()-t0)
        history.append(record)
        ckpt=root/f'checkpoint-{step+1:04d}'; ckpt.mkdir()
        policy.save_pretrained(ckpt); tok.save_pretrained(ckpt)
        torch.save(critic.state_dict(),ckpt/'value_head.pt')
        torch.save(dict(step=step+1,optimizer=opt.state_dict(),history=history,config=config,
                        torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),python_rng=random.getstate()),ckpt/'training_state.pt')
        save(ckpt/'metrics.json',record); (ckpt/'COMPLETE').write_text('ok\n'); commit()
        print('PPO STEP COMPLETE',json.dumps(record),flush=True)
    after_eval=eval_set(policy,tok,allowed)
    save(root/'eval_after.json',after_eval)
    summary=dict(algorithm='token-level-ppo',config=config,steps=steps,optimizer_updates=updates,
                 parameters_updated=True,history=history,eval_before=before_eval,eval_after=after_eval,
                 elapsed_seconds=time.perf_counter()-start,peak_gpu_memory_gib=torch.cuda.max_memory_allocated()/1024**3)
    save(root/'summary.json',summary); commit()
    print('WSP TRAINING COMPLETE',json.dumps(summary),flush=True)
    return summary
