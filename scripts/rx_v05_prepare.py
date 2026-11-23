#!/usr/bin/env python3
"""Local, executed references with semantic-instance and AST-structure splits."""
from __future__ import annotations
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

from revolution_x.llm import DEFAULT_SYSTEM

FAMILIES = ('sum', 'signed', 'double_loop', 'range', 'even', 'slice', 'mapping', 'weighted')
UNSEEN = ('squares', 'product')
COUNTS = {'train': 48, 'valid': 6, 'test': 8}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def program(family, values):
    a, b, c, d = values
    if family == 'sum':
        return f'nums = [{a}, {b}, {c}, {d}]\nprint(sum(nums))'
    if family == 'signed':
        return f'nums = [{a}, -{b}, {c}, -{d}]\nprint(sum(nums))'
    if family == 'double_loop':
        return f'nums = [{a}, {b}, {c}]\nresult = 0\nfor number in nums:\n    result += 2 * number\nprint(result)'
    if family == 'range':
        return f'result = 0\nfor number in range({a % 8}, {a % 8 + (b % 5 + 2) * (c % 4 + 2)}, {c % 4 + 2}):\n    result += number\nprint(result)'
    if family == 'even':
        return f'nums = [{a}, {b}, {c}, {d}, {a+1}, {b+1}]\nprint(sum(number for number in nums if number % 2 == 0))'
    if family == 'slice':
        return f'nums = [{a}, {b}, {c}, {d}, {a+2}, {b+2}]\nprint(sum(nums[::2]))'
    if family == 'mapping':
        return f'lookup = {{"first": {a}, "second": {b}, "third": {c}}}\nprint(lookup["first"] + lookup["third"])'
    if family == 'weighted':
        return f'nums = [{a}, {b}, {c}, {d}]\nprint(sum(position * number for position, number in enumerate(nums, 1)))'
    if family == 'squares':
        return f'nums = [{a % 9 + 1}, {b % 9 + 1}, {c % 9 + 1}]\nprint(sum(number ** 2 for number in nums))'
    if family == 'product':
        return f'result = 1\nfor number in [{a % 6 + 1}, {b % 6 + 1}, {c % 6 + 1}]:\n    result *= number\nprint(result)'
    raise ValueError(family)


def wrap(code, split):
    if split == 'train':
        return code
    body, last = code.rsplit('\n', 1)
    assert last.startswith('print(') and last.endswith(')')
    expr = last[len('print('):-1]
    if split == 'valid':
        return 'def solve():\n' + '\n'.join('    '+s for s in (body+'\nreturn '+expr).splitlines()) + '\nprint(solve())'
    # Different structural context: body at module level, answer printed by helper.
    return body + '\ndef display(value):\n    print(value)\ndisplay(' + expr + ')'


def structure(code):
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            node.value = 0 if isinstance(node.value, (int, float)) else 'TEXT'
        if isinstance(node, ast.Name):
            node.id = node.id if node.id in ('sum', 'print', 'range', 'enumerate') else 'NAME'
        if isinstance(node, ast.arg):
            node.arg = 'ARG'
        if isinstance(node, ast.FunctionDef):
            node.name = 'FUNC'
    return digest(ast.dump(tree, include_attributes=False).encode())


def execute_reference(code):
    # Input is generated ONLY by the fixed templates above, never model output.
    result = subprocess.run([sys.executable, '-I', '-S', '-c', code],
                            timeout=2, capture_output=True, text=True, check=True)
    text = result.stdout.strip()
    if not text.lstrip('-').isdigit() or '\n' in text or result.stderr:
        raise ValueError('Invalid reference')
    return text


def prepare(output: Path, data_root: Path, counts=None):
    counts = counts or COUNTS
    rng = random.Random(25071123)
    # Index all prior heldouts. Only previous TRAIN rows may be replayed.
    exclusions = set()
    source_hashes = {}
    for path in sorted(data_root.rglob('*')):
        if path.is_file() and path.suffix in ('.json', '.jsonl') and path.parent != output:
            if any(t in path.name for t in ('valid', 'test', 'heldout', 'eval_smoke')):
                raw = path.read_bytes()
                source_hashes[str(path.relative_to(data_root))] = digest(raw)
                rows = ([json.loads(s) for s in raw.splitlines() if s.strip()]
                        if path.suffix == '.jsonl' else json.loads(raw))
                if isinstance(rows, list):
                    for row in rows:
                        if 'messages' in row:
                            exclusions.update(m['content'] for m in row['messages'] if m['role'] == 'user')
                        elif 'question' in row:
                            exclusions.add(row['question'])
    generated, audit = {}, []
    used_instances = set()
    split_structures = {}
    for split in ('train', 'valid', 'test'):
        rows, structures = [], set()
        families = FAMILIES + (UNSEEN if split == 'test' else ())
        for family in families:
            k = 0
            while k < counts[split]:
                vals = tuple(rng.randint(2, 45) for _ in range(4))
                base = program(family, vals)
                instance = digest(base.encode())
                if instance in used_instances:
                    continue
                used_instances.add(instance)
                code = wrap(base, split)
                expected = execute_reference(code)
                # Executing the unwrapped program independently verifies wrappers.
                if execute_reference(base) != expected:
                    raise ValueError('Wrapper changed semantics')
                lang = 'ar' if k % 4 == 0 else 'en'
                question = ('شنو يطبع كود Python 3 التالي؟ اكتب الناتج فقط.\n' if lang == 'ar'
                            else 'Determine the exact output of this Python 3 program. Output only.\n')
                question += '```python\n' + code + '\n```'
                if question in exclusions:
                    raise ValueError('Prior heldout overlap')
                key = structure(code)
                structures.add(key)
                rows.append({'messages': [{'role': 'system', 'content': DEFAULT_SYSTEM},
                    {'role': 'user', 'content': question}, {'role': 'assistant', 'content': expected}]})
                audit.append({'split': split, 'family': family, 'language': lang,
                    'semantic_instance_sha256': instance, 'structure_sha256': key,
                    'code_sha256': digest(code.encode()), 'reference': expected})
                k += 1
        rng.shuffle(rows)
        generated[split] = rows
        split_structures[split] = structures
    if any(split_structures[a] & split_structures[b] for a, b in
           (('train','valid'), ('train','test'), ('valid','test'))):
        raise ValueError('AST template leakage')
    prior = data_root/'lora_v02/train.jsonl'
    originals = [json.loads(s) for s in prior.read_text().splitlines()]
    eligible = [r for r in originals if r['messages'][1]['content'] not in exclusions]
    replay_n = min(len(generated['train']) // 4, len(eligible))
    replay = rng.sample(eligible, replay_n)
    generated['train'].extend(replay)
    rng.shuffle(generated['train'])
    blobs = {s+'.jsonl': ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows).encode()
             for s, rows in generated.items()}
    for split in ('valid', 'test'):
        qa = [{'id':f'v05-{split}-{i:04}', 'question':r['messages'][1]['content'],
               'answer':r['messages'][2]['content'], 'messages': r['messages'][:-1]}
              for i, r in enumerate(generated[split])]
        blobs[split+'_qa.json'] = (json.dumps(qa, ensure_ascii=False, indent=2)+'\n').encode()
    blobs['provenance.jsonl'] = ''.join(json.dumps(r)+'\n' for r in audit).encode()
    manifest = {'version':'v0.5-executed-grouped-1', 'seed':25071123,
        'source':'Locally authored fixed Python templates, verified by isolated CPython execution',
        'rights':'Synthetic local code; project MIT license; no external data or model-generated references',
        'splitting':'Disjoint semantic instances AND disjoint normalized AST structures; all paraphrases stay together',
        'family_counts': dict(Counter((r['split']+'/'+r['family']) for r in audit)),
        'counts':{s:len(rows) for s, rows in generated.items()}, 'retention_train_replay':replay_n,
        'replay_source_sha256':digest(prior.read_bytes()), 'excluded_heldout_files':source_hashes,
        'structure_counts': {s:len(x) for s,x in split_structures.items()},
        'files':{n:{'sha256':digest(v),'bytes':len(v)} for n,v in blobs.items()},
        'limitations':['Related synthetic arithmetic concepts across splits; no claim of broad coding skill',
            'Test-only squares/product families are a narrow transfer probe',
            'Legacy validation sets used only for screening, never for training']}
    blobs['manifest.json'] = (json.dumps(manifest, ensure_ascii=False, indent=2)+'\n').encode()
    for name, raw in blobs.items():
        path = output/name
        if path.exists() and path.read_bytes() != raw:
            raise FileExistsError(path)
    output.mkdir(parents=True, exist_ok=True)
    for name, raw in blobs.items():
        if not (output/name).exists():
            (output/name).write_bytes(raw)
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, default=Path('data/lora_v05'))
    p.add_argument('--data-root', type=Path, default=Path('data'))
    a = p.parse_args()
    print(json.dumps(prepare(a.output, a.data_root), ensure_ascii=False, indent=2))
