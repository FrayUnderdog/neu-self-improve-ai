import csv
import json
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from agent import QwenGenerator
from part2_agent import LogicAgent, DIRECT
from part2_task import ROOT, MODEL_ID, MODEL_REVISION, read_rows, label, exact_match

METHODS = ('direct','base','part1','part2')
PART1 = Path('/checkpoints/part1/flow-part1-50/checkpoint-0050')


def evaluate(method, split, limit, run_name, steps, commit):
    assert method in (*METHODS,'all') and split in ('validation','test') and limit>=0
    import re
    assert re.fullmatch(r'[A-Za-z0-9_-]+',run_name) and 1<=steps<=500
    manifest=json.loads((ROOT/'manifest.json').read_text())
    records=read_rows(split+'.jsonl')
    assert len(records)==manifest[split+'_samples']
    if limit:
        records=records[:limit]
    target=Path(f'/checkpoints/part2/{run_name}/checkpoint-{steps:04d}')
    selected=METHODS if method=='all' else (method,)
    for name,path in [('part1',PART1),('part2',target)]:
        if name in selected:
            assert (path/'COMPLETE').is_file(), f'Missing complete adapter: {path}'
            assert json.loads((path/'adapter_config.json').read_text())['base_model_name_or_path']==MODEL_ID
    torch.manual_seed(42)
    tokenizer=AutoTokenizer.from_pretrained(MODEL_ID,revision=MODEL_REVISION,padding_side='left')
    if tokenizer.pad_token is None:
        tokenizer.pad_token=tokenizer.eos_token
    base=AutoModelForCausalLM.from_pretrained(MODEL_ID,revision=MODEL_REVISION,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda')
    base.eval()
    model=base
    summaries=[]
    suffix='full' if not limit else f'sample-{limit}'
    directory=Path(f'/results/part2/{split}-{suffix}-{run_name}-{steps}')
    directory.mkdir(parents=True,exist_ok=True)
    for name in selected:
        if name in ('part1','part2'):
            path=PART1 if name=='part1' else target
            if not isinstance(model,PeftModel):
                model=PeftModel.from_pretrained(base,str(path),adapter_name=name,is_trainable=False)
            else:
                model.load_adapter(str(path),adapter_name=name,is_trainable=False)
            model.set_adapter(name)
        model.eval()
        gen=QwenGenerator(model,tokenizer)
        agent=LogicAgent(gen,max_turns=3)
        results=[]
        start=time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        with (directory/f'{name}-predictions.jsonl').open('w') as f:
            for i,row in enumerate(records,1):
                if name=='direct':
                    answer=gen(system=DIRECT,content=row['question'],role='direct',max_tokens=32)['text']
                    result=dict(answer=answer,trace=[],turns=0,check_count=0)
                else:
                    result=agent.solve(row['question'],sample=False)
                answer=result['answer']
                r=dict(**row,prediction=answer,predicted_label=label(answer),exact_match=exact_match(answer,row['answers']),
                       turns=result['turns'],check_count=result['check_count'],trace=result['trace'])
                results.append(r)
                f.write(json.dumps(r,ensure_ascii=False)+'\n')
                f.flush()
                if i%10==0 or i==len(records):
                    elapsed=time.perf_counter()-start
                    print(f'{name} [{i}/{len(records)}] Correct={sum(x["exact_match"] for x in results)} ETA={elapsed/i*(len(records)-i)/60:.1f}min',flush=True)
                if i%25==0:
                    commit()
        difficulty={}
        for key in sorted({r['source'] if split=='test' else str(r['difficulty']) for r in results}):
            subset=[r for r in results if (r['source'] if split=='test' else str(r['difficulty']))==key]
            correct=sum(r['exact_match'] for r in subset)
            difficulty[key]=dict(total=len(subset),correct=correct,accuracy=correct/len(subset))
        n=len(results)
        correct=sum(r['exact_match'] for r in results)
        summary=dict(method=name,split=split,total=n,correct=correct,accuracy=correct/n,
                     valid_label_rate=sum(r['predicted_label'] is not None for r in results)/n,
                     prediction_counts=dict(Counter(r['predicted_label'] or 'INVALID' for r in results)),
                     by_difficulty=difficulty,average_turns=sum(r['turns'] for r in results)/n,
                     average_checks=sum(r['check_count'] for r in results)/n,
                     invalid_plans=sum(t['tool'] is None for r in results for t in r['trace']),
                     elapsed_seconds=time.perf_counter()-start,peak_gpu_memory_gib=torch.cuda.max_memory_allocated()/1024**3,
                     model=MODEL_ID,model_revision=MODEL_REVISION,dataset_revision=manifest['dataset_revision'],
                     eval_revision=manifest['eval_revision'],metric='strict_label_accuracy',max_turns=3,
                     adapter=str(PART1 if name=='part1' else target) if name in ('part1','part2') else None)
        (directory/f'{name}-summary.json').write_text(json.dumps(summary,indent=2))
        summaries.append(summary)
        commit()
        print('PART2 SUMMARY\n'+json.dumps(summary,indent=2),flush=True)
    if method=='all':
        (directory/'comparison.json').write_text(json.dumps(summaries,indent=2))
        with (directory/'comparison.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['method','total','correct','accuracy','valid_label_rate','easy_accuracy','medium_accuracy','hard_accuracy','average_turns','elapsed_seconds'])
            writer.writeheader()
            for s in summaries:
                out={k:s[k] for k in writer.fieldnames if k in s}
                for d in ('easy','medium','hard'):
                    out[d+'_accuracy']=s['by_difficulty'].get(d,{}).get('accuracy')
                writer.writerow(out)
        commit()
    return summaries
