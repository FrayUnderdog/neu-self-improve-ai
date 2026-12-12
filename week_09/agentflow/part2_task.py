import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('/cache/week09-part2')
MODEL_ID = 'Qwen/Qwen2.5-7B-Instruct'
MODEL_REVISION = 'a09a35458c702b33eeacc393d103063234e8bc28'
LABELS = ('Entailment', 'Contradiction', 'Unknown')
SEED = 42


def label(text):
    if not isinstance(text, str):
        return None
    text = text.strip()
    match = re.fullmatch(r'```(?:text|plaintext)?\s*\n?\s*(Entailment|Contradiction|Unknown)\s*```', text, re.I)
    if match:
        text = match.group(1)
    return next((v for v in LABELS if text.casefold() == v.casefold()), None)


def exact_match(prediction, answers):
    prediction = label(prediction)
    return int(prediction is not None and any(prediction == label(a) for a in answers))


def normalize(text):
    return ' '.join(text.casefold().split())


def scenario_key(question):
    # Official examples share a scenario but ask different conclusions.
    parts = re.split(r'\bquestion\s*:', question, flags=re.I)
    if len(parts) < 2:
        raise ValueError('Expected Question: separator in raw puzzle; inspect schema before training')
    return normalize(':'.join(parts[:-1]))


def read_rows(name):
    return [json.loads(s) for s in (ROOT/name).read_text().splitlines() if s.strip()]


def convert(row, source, i):
    meta = row['meta']
    if isinstance(meta, str):
        meta = json.loads(meta)
    question = meta.get('question')
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f'Missing meta.question: {source} row {i}')
    answer = label(row['answer'])
    if answer is None:
        raise ValueError(f'Unexpected answer encoding: {source} row {i}')
    question = question.strip()
    scenario_key(question)
    return dict(id=f'{source}-{i}', question=question, answers=[answer], source=source,
                original_id=str(meta.get('id', '')), difficulty=meta.get('difficulty_level', source))


def write_rows(name, rows):
    (ROOT/name).write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))


def prepare_normalized():
    raw = json.loads((ROOT/'raw-manifest.json').read_text())
    assert raw['raw_train_samples'] == 3414
    test = []
    for difficulty in ('easy','medium','hard'):
        rows = [convert(r,difficulty,i) for i,r in enumerate(read_rows(f'raw-eval-{difficulty}.jsonl'))]
        assert len(rows) == raw['evaluation_counts'][difficulty] == 50
        test.extend(rows)
    test_q = {normalize(r['question']) for r in test}
    test_s = {scenario_key(r['question']) for r in test}
    test_ids = {r['original_id'] for r in test if r['original_id']}
    groups = defaultdict(list)
    seen = set()
    removed = Counter()
    for i, row in enumerate(read_rows('raw-train.jsonl')):
        r = convert(row,'train',i)
        q, s = normalize(r['question']), scenario_key(r['question'])
        if q in test_q or s in test_s or (r['original_id'] and r['original_id'] in test_ids):
            removed['test_overlap'] += 1
            continue
        if q in seen:
            removed['duplicate_question'] += 1
            continue
        seen.add(q)
        groups[s].append(r)
    rng = random.Random(SEED)
    keys = sorted(groups)
    rng.shuffle(keys)
    # Entire scenario groups are assigned to just one split. Unused rows are discarded.
    train, validation = [], []
    for k in keys:
        rows = groups[k][:]
        rng.shuffle(rows)
        if len(train) < 500:
            train.extend(rows[:500-len(train)])
        elif len(validation) < 100:
            validation.extend(rows[:100-len(validation)])
        else:
            break
    assert len(train)==500 and len(validation)==100, 'Insufficient non-overlapping data'
    def keys_of(rows):
        return {scenario_key(r['question']) for r in rows}
    assert not keys_of(train)&keys_of(validation)
    assert not (keys_of(train)|keys_of(validation))&test_s
    assert not {normalize(r['question']) for r in train+validation}&test_q
    rng.shuffle(train)
    rng.shuffle(validation)
    for name, rows in [('train',train),('validation',validation),('test',test)]:
        write_rows(name+'.jsonl',rows)
    manifest = dict(dataset='Enigmata/knights_and_knaves', dataset_revision=raw['train_revision'],
                    eval_revision=raw['eval_revision'], model=MODEL_ID, model_revision=MODEL_REVISION,
                    seed=SEED, train_samples=len(train), validation_samples=len(validation), test_samples=len(test),
                    exact_question_overlap=0, normalized_scenario_overlap=0, removed=dict(removed),
                    train_labels=dict(Counter(r['answers'][0] for r in train)),
                    train_difficulty=dict(Counter(str(r['difficulty']) for r in train)),
                    task_version='logic-v1')
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('=== Part 2 Normalized Manifest ===\n'+json.dumps(manifest,indent=2))
    return manifest


RULES = 'Knights always tell the truth. Knaves always lie. Entailment means the queried statement is true in every consistent assignment; Contradiction means false in every consistent assignment; Unknown means both are possible.'


def test():
    assert label('```\nEntailment\n```')=='Entailment'
    assert label(' contradiction ')=='Contradiction'
    assert label('Entailment or Unknown') is None
    assert exact_match('Unknown',['Unknown'])==1
    assert exact_match('',['Unknown'])==0
    assert scenario_key('Island story. Question: Is Alice a knight?')==scenario_key('Island story. Question: Is Bob a knave?')
    print('Part 2 label and scenario tests passed.')

if __name__=='__main__':
    test()
