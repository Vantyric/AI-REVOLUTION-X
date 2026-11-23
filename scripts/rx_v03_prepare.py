#!/usr/bin/env python3
"""Prepare a controlled v0.3 pilot from existing v0.2 data, without overwrites.

Half of training prompts become short, verifiable worked examples; validation and
heldout test remain unchanged. This is synthetic task-format data, not general AI.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

VERSION = 'v0.3-controlled-pilot-1'
SUFFIX = '\nReply with only the final answer, no explanation.'


def digest(raw):
    return sha256(raw).hexdigest()


def examples(path):
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.decode('utf8').splitlines() if line.strip()]
    if not rows:
        raise ValueError(f'Empty input: {path}')
    for i, row in enumerate(rows):
        ms = row.get('messages')
        if not (isinstance(ms, list) and len(ms) == 3 and
                [m.get('role') for m in ms] == ['system', 'user', 'assistant']):
            raise ValueError(f'Expected simple chat JSONL at {path}:{i+1}')
        if not all(isinstance(m.get('content'), str) for m in ms):
            raise ValueError(f'Non-string content at {path}:{i+1}')
    return rows, digest(raw)


def worked(q, answer):
    # Parsing is intentionally restrictive: never invent intermediate values.
    x = q.removesuffix(SUFFIX)
    def match(pattern):
        m = re.search(pattern, x)
        return tuple(int(v) for v in m.groups()) if m else None

    if (ab := match(r'^What is (\d+) \+ (\d+)\?$')):
        a,b = ab; explanation = f'{a} + {b} = {a+b}.'; expected = str(a+b)
    elif (ab := match(r'^Compute (\d+) - (\d+)\.$')):
        a,b = ab; explanation = f'{a} - {b} = {a-b}.'; expected = str(a-b)
    elif (ab := match(r'^What is (\d+) \* (\d+)\?$')):
        a,b = ab; explanation = f'{a} × {b} = {a*b}.'; expected = str(a*b)
    elif (ab := match(r'^Compute (\d+) / (\d+)\. Give an integer\.$')):
        a,b = ab
        if b == 0 or a % b: raise ValueError(f'Non-integer division: {q}')
        explanation = f'{a} ÷ {b} = {a//b}.'; expected = str(a//b)
    elif (ab := match(r'^Solve for x: x \+ (\d+) = (\d+)\. Give x only\.$')):
        a,b = ab; explanation = f'x = {b} - {a} = {b-a}.'; expected = str(b-a)
    elif (ab := match(r'^In Python, what is the output of print\(sum\(\[(\d+), (\d+), 2\]\)\)\?$')):
        a,b = ab; explanation = f'Python sum([{a}, {b}, 2]) returns {a+b+2}.'; expected = str(a+b+2)
    elif (ab := match(r'^Is (\d+) greater than (\d+)\? Answer yes or no\.$')):
        a,b = ab; expected = 'yes' if a>b else 'no'
        explanation = f'{a} is {"greater than" if a>b else "not greater than"} {b}.'
    elif (ab := match(r'^احسب (\d+) \+ (\d+) وأجب بالعدد فقط\.$')):
        a,b = ab; explanation = f'نجمع {a} و{b} فنحصل على {a+b}.'; expected = str(a+b)
    else:
        raise ValueError(f'Unsupported synthetic prompt; refusing to guess: {q!r}')
    if answer != expected:
        raise ValueError(f'Answer mismatch for {q!r}: {answer!r} vs computed {expected!r}')
    if x.startswith('احسب '):
        return (re.sub(r'وأجب بالعدد فقط\.', 'واشرح العملية في جملة واحدة ثم اكتب الجواب النهائي.', x),
                explanation + f'\nالجواب النهائي: {answer}')
    # Remove contradictory final-only clauses and add an explicit new task.
    x = x.replace(' Give x only.', '').replace(' Give an integer.', '')
    x = x.replace(' Answer yes or no.', '')
    return (x + '\nShow one short, checked step, then give the final answer.',
            explanation + f'\nFinal: {answer}')


def create(source, output):
    if output.resolve() == source.resolve():
        raise ValueError('Output must differ from the source')
    original = {}
    source_hashes = {}
    for split in ('train','valid','test'):
        original[split], source_hashes[split] = examples(source / f'{split}.jsonl')
    updated = []
    rich = 0
    for i, row in enumerate(original['train']):
        clean = {'messages': [dict(m) for m in row['messages']]}
        q = clean['messages'][1]['content']
        ans = clean['messages'][2]['content']
        if i % 2 == 0:
            prompt, response = worked(q, ans)
            clean['messages'][1]['content'] = prompt
            clean['messages'][2]['content'] = response
            rich += 1
        updated.append(clean)
    out_rows = {'train':updated, 'valid':original['valid'], 'test':original['test']}
    hashes = {}
    data = {}
    for split, rows in out_rows.items():
        data[f'{split}.jsonl'] = (b''.join((json.dumps(row, ensure_ascii=False, separators=(',',':')) + '\n').encode('utf8') for row in rows) if split=='train' else (source/f'{split}.jsonl').read_bytes())
        hashes[split] = {'count':len(rows), 'sha256':digest(data[f'{split}.jsonl'])}
    manifest = {'version': VERSION, 'source_sha256':source_hashes,
                'files':hashes, 'rich_examples':rich,
                'caveats':['Synthetic narrowly verified examples; NOT an intelligence benchmark',
                           'Original v0.2 test split is preserved untouched',
                           'No existing checkpoints or model weights are changed']}
    validation = [{'id':f'v03-valid-{i+1:04d}', 'question':row['messages'][1]['content'].removesuffix(SUFFIX), 'answer':row['messages'][2]['content']} for i,row in enumerate(original['valid'])]
    data['valid_qa.json'] = (json.dumps(validation, ensure_ascii=False, indent=2)+'\n').encode('utf8')
    manifest['validation_qa_sha256'] = digest(data['valid_qa.json'])
    data['manifest.json'] = (json.dumps(manifest, indent=2, ensure_ascii=False)+'\n').encode('utf8')
    for name, blob in data.items():
        p = output/name
        if p.exists() and p.read_bytes()!=blob:
            raise FileExistsError(f'Refusing to overwrite altered data: {p}')
    output.mkdir(parents=True, exist_ok=True)
    for name, blob in data.items():
        p = output/name
        if not p.exists():p.write_bytes(blob)
    return manifest


def main():
    p=argparse.ArgumentParser(description='Prepare separate, deterministic v0.3 pilot dataset')
    p.add_argument('--source',type=Path,default=Path('data/lora_v02'))
    p.add_argument('--output',type=Path,default=Path('data/lora_v03_pilot'))
    a=p.parse_args()
    print(json.dumps(create(a.source,a.output),indent=2,ensure_ascii=False))

if __name__ == '__main__':
    main()
