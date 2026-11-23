#!/usr/bin/env python3
"""Create a reproducible, executed Python-code SFT curriculum.

No data is taken from previous validation/test splits. Python programs are emitted
from hardcoded safe templates and their outputs are checked with Python itself.
No network, model access or training. Refuse changed existing outputs.
"""
from __future__ import annotations
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys

VERSION = 'v0.4-executed-python-pilot-1'
MODEL = 'mlx-community/Qwen3-4B-Instruct-2507-4bit'
FAMILIES = ('sum4','sum_negative','loop_sum','step_range','filter_evens',
            'slice_sum','dictionary','function','enumerate','nested_loop')
SPLIT_N = {'train': 64, 'valid': 16, 'test': 16}  # per family
SEEDS = {'train': 4104, 'valid': 5104, 'test': 6104}
SYSTEM = ('You are a careful programming assistant. Return exactly the output requested, '
          'with no commentary or Markdown.')


def make_code(family: str, rng: random.Random) -> str:
    x = lambda a,b: rng.randint(a,b)
    if family == 'sum4':
        a,b,c,d = (x(5,120),x(3,99),x(3,70),x(3,60))
        return f'print(sum([{a}, {b}, {c}, {d}]))'
    if family == 'sum_negative':
        a,b,c = (x(20,110),x(10,80),x(4,60))
        return f'nums = [{a}, -{b}, {c}, -3]\nprint(sum(nums))'
    if family == 'loop_sum':
        a,b,c = (x(2,30),x(4,32),x(5,40))
        return f'values = [{a}, {b}, {c}]\ntotal = 0\nfor value in values:\n    total += value * 2\nprint(total)'
    if family == 'step_range':
        start=x(1,12); step=x(2,5); n=x(3,8); stop=start+step*n
        return f'total = 0\nfor n in range({start}, {stop}, {step}):\n    total += n\nprint(total)'
    if family == 'filter_evens':
        values=[x(1,45) for _ in range(6)]
        return f'values = {values!r}\nprint(sum(n for n in values if n % 2 == 0))'
    if family == 'slice_sum':
        values=[x(4,45) for _ in range(7)]
        return f'values = {values!r}\nprint(sum(values[1:6:2]))'
    if family == 'dictionary':
        a,b,c=(x(10,90),x(10,90),x(10,90))
        return f'counts = {{"red": {a}, "blue": {b}, "green": {c}}}\nprint(counts["blue"] + counts["green"])'
    if family == 'function':
        a,b,c=(x(3,25),x(4,25),x(1,19))
        return f'def compute(a, b):\n    return a * 2 + b\nprint(compute({a}, {b}) - {c})'
    if family == 'enumerate':
        vals=[x(1,18) for _ in range(4)]
        return f'items = {vals!r}\nprint(sum(i * x for i, x in enumerate(items, start=1)))'
    if family == 'nested_loop':
        a,b,c=(x(2,5),x(2,6),x(1,5))
        return f'total = 0\nfor i in range({a}):\n    for j in range({b}):\n        total += i + j + {c}\nprint(total)'
    raise ValueError(f'Unknown family: {family}')


def executed_output(code: str) -> str:
    """Run only our hardcoded template output, never arbitrary uploaded scripts."""
    result = subprocess.run([sys.executable,'-I','-S','-c',code],
                            capture_output=True,text=True,timeout=3,check=True)
    out=result.stdout.strip()
    if not out or '\n' in out or not out.lstrip('-').isdigit():
        raise ValueError('Template produced non-integer or multiline output')
    return out


def row(code: str, answer: str, *, arabic: bool) -> dict:
    prompt=('ما ناتج تنفيذ كود Python 3 التالي؟ أجب بالمخرجات فقط دون شرح.\n'
            if arabic else 'What exactly does this Python 3 code print? Reply with output only.\n')
    prompt+='```python\n'+code+'\n```'
    return {'messages':[{'role':'system','content':SYSTEM},
                        {'role':'user','content':prompt},
                        {'role':'assistant','content':answer}]}


def render(rows: list[dict]) -> bytes:
    return ''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows).encode('utf8')


def qa(rows: list[dict], split: str) -> bytes:
    output=[{'id':f'v04-{split}-{i:04d}',
             'question':r['messages'][1]['content'],
             'answer':r['messages'][2]['content']} for i,r in enumerate(rows,1)]
    return (json.dumps(output,ensure_ascii=False,indent=2)+'\n').encode('utf8')


def prepare(output: Path, retention_source: Path, *, per_family: dict | None=None) -> dict:
    counts=per_family or SPLIT_N
    seen=set(); generated={}; distributions={}
    for split in ('train','valid','test'):
        rng=random.Random(SEEDS[split]); rows=[]; families=Counter()
        for fam in FAMILIES:
            k=0; attempts=0
            while k < counts[split]:
                attempts+=1
                if attempts>10000:raise RuntimeError('Insufficient unique programs')
                code=make_code(fam,rng)
                if code in seen:continue
                seen.add(code)
                answer=executed_output(code)
                rows.append(row(code,answer,arabic=bool(k%4==0)))
                families[fam]+=1;k+=1
        rng.shuffle(rows)
        generated[split]=rows
        distributions[split]=dict(sorted(families.items()))
    # Keep a separate general capability retention sample from previous TRAIN only.
    source=retention_source/'train.jsonl'
    if not source.is_file():raise FileNotFoundError(f'Missing prior training dataset: {source}')
    originals=[json.loads(line) for line in source.read_text(encoding='utf8').splitlines() if line.strip()]
    if len(originals)<240:raise ValueError('Expected at least 240 old training records')
    rng=random.Random(7064)
    keep=[originals[i] for i in sorted(rng.sample(range(len(originals)),240))]
    for old in keep:
        msgs=old.get('messages',[])
        if [m.get('role') for m in msgs]!=['system','user','assistant']:
            raise ValueError('Unexpected retention message format')
    generated['train'].extend(keep)
    rng.shuffle(generated['train'])
    blobs={f'{s}.jsonl':render(generated[s]) for s in ('train','valid','test')}
    for s in ('valid','test'):
        blobs[f'{s}_qa.json']=qa(generated[s],s)
    def h(data):return sha256(data).hexdigest()
    manifest={'version':VERSION,'model':MODEL,'generation_seeds':SEEDS,
              'new_python_examples_per_family':counts,
              'families':list(FAMILIES),'distribution':distributions,
              'retention_count':len(keep),'retention_source_train_sha256':h(source.read_bytes()),
              'dataset':{name:{'count':len(generated[name.split('.')[0].replace('_qa','')]) if name.endswith('jsonl') else None,
                               'sha256':h(blob)} for name,blob in blobs.items()},
              'limitations':['Only synthetic Python snippet outputs; not full coding ability',
                             'Original v0.3 validation/test never used for training',
                             'New v0.4 test reserved, not used in training pilot',
                             'Hardcoded safe templates are executed with local Python',
                             'Prior adapters and source files unchanged']}
    blobs['manifest.json']=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode('utf8')
    if output.resolve()==retention_source.resolve():raise ValueError('Output must be distinct')
    for name, blob in blobs.items():
        path=output/name
        if path.exists() and path.read_bytes()!=blob:
            raise FileExistsError(f'Output exists with different content: {path}')
    output.mkdir(parents=True,exist_ok=True)
    for name,blob in blobs.items():
        p=output/name
        if not p.exists():p.write_bytes(blob)
    return manifest


def main():
    p=argparse.ArgumentParser(description='Prepare independent v0.4 code reasoning curriculum')
    p.add_argument('--output',type=Path,default=Path('data/lora_v04_pilot'))
    p.add_argument('--retention-source',type=Path,default=Path('data/lora_v03_pilot'))
    args=p.parse_args()
    print(json.dumps(prepare(args.output,args.retention_source),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
