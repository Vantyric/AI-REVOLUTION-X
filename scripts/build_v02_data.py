#!/usr/bin/env python3
"""Generate a broader, deterministic instruction-tuning curriculum and held-out set.

This data is synthetic and meant to improve *format and narrow task reliability*.
It is not equivalent to teaching general reasoning or world knowledge.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path
from collections import Counter

SYSTEM = (
    "You are REVOLUTION-X v0.1, a local experimental language model. "
    "Be accurate, explain uncertainty, and reply in the user's language."
)
SUFFIX = "\nReply with only the final answer, no explanation."


def candidates(seed=20261123, per_domain=150):
    rng = random.Random(seed)
    pool = []
    seen = set()
    for domain in ("add", "subtract", "multiply", "divide", "algebra", "python", "logic", "arabic"):
        n = 0
        while n < per_domain:
            a, b, c = rng.randint(2, 199), rng.randint(2, 99), rng.randint(2, 35)
            if domain == "add":
                key = (domain, a, b)
                q, answer = f"What is {a} + {b}?", str(a+b)
            elif domain == "subtract":
                key = (domain, a, b)
                q, answer = f"Compute {a+b} - {b}.", str(a)
            elif domain == "multiply":
                key = (domain, a % 38 + 2, b % 29 + 2)
                x, y = key[1:]
                q, answer = f"What is {x} * {y}?", str(x*y)
            elif domain == "divide":
                key = (domain, a % 45 + 2, b % 16 + 2)
                x, y = key[1:]
                q, answer = f"Compute {x*y} / {y}. Give an integer.", str(x)
            elif domain == "algebra":
                key = (domain, a % 89 + 1, b % 71 + 1)
                x, y = key[1:]
                q, answer = f"Solve for x: x + {y} = {x+y}. Give x only.", str(x)
            elif domain == "python":
                key = (domain, a % 67 + 1, b % 61 + 1)
                x, y = key[1:]
                q, answer = f"In Python, what is the output of print(sum([{x}, {y}, 2]))?", str(x+y+2)
            elif domain == "logic":
                key = (domain, a, b)
                q, answer = f"Is {a} greater than {b}? Answer yes or no.", "yes" if a>b else "no"
            else:
                # Reuse the language-independent key so the same arithmetic pair
                # cannot appear in different train/test splits in English/Arabic.
                key = ("add", a, b)
                q, answer = f"احسب {a} + {b} وأجب بالعدد فقط.", str(a+b)
            if key in seen:
                continue
            seen.add(key)
            pool.append({"id": f"{domain}-{n:04d}", "domain": domain,
                         "question": q, "answer": answer,
                         "semantic_key": [*key]})
            n += 1
    return pool


def split_candidates(seed=20261123, per_domain=150):
    rows = candidates(seed, per_domain)
    rng = random.Random(seed + 1)
    result = {"train": [], "valid": [], "test": []}
    for domain in sorted({x["domain"] for x in rows}):
        domain_rows = [x for x in rows if x["domain"] == domain]
        rng.shuffle(domain_rows)
        train_end = round(len(domain_rows)*0.7)
        valid_end = round(len(domain_rows)*0.85)
        for split, part in (("train", domain_rows[:train_end]),
                            ("valid", domain_rows[train_end:valid_end]),
                            ("test", domain_rows[valid_end:])):
            result[split].extend(part)
    for split in result:
        rng.shuffle(result[split])
    assert len({tuple(r['semantic_key']) for p in result.values() for r in p}) == sum(map(len,result.values()))
    return result


def _payload(splits):
    files = {}
    manifest = {"version": "v0.2-curriculum-1", "purpose": "Synthetic instruction-format training only",
                "warning": "Not a benchmark of general model intelligence; held-out means exact examples not reused",
                "files": {}, "domains": {}}
    for split, rows in splits.items():
        examples = []
        for r in rows:
            examples.append({"messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": r['question'] + SUFFIX},
                {"role": "assistant", "content": r['answer']},
            ]})
        raw = ''.join(json.dumps(row,ensure_ascii=False,separators=(',', ':'))+'\n' for row in examples).encode('utf8')
        files[f'{split}.jsonl'] = raw
        manifest['files'][split] = {'count':len(rows),'sha256':hashlib.sha256(raw).hexdigest()}
        manifest['domains'][split] = dict(Counter(r['domain'] for r in rows))
    heldout = [{k:r[k] for k in ('id','question','answer','domain')} for r in splits['test']]
    files['heldout_qa.json'] = (json.dumps(heldout,ensure_ascii=False,indent=2)+'\n').encode('utf8')
    manifest['heldout_sha256'] = hashlib.sha256(files['heldout_qa.json']).hexdigest()
    files['manifest_v02.json'] = (json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode('utf8')
    return files, manifest


def build(target: Path, seed=20261123, per_domain=150):
    files, manifest = _payload(split_candidates(seed, per_domain))
    # All-or-nothing validation before touching any existing file.
    for name, raw in files.items():
        dst = target / name
        if dst.exists() and dst.read_bytes() != raw:
            raise FileExistsError(f'Refusing to overwrite changed dataset: {dst}')
    target.mkdir(parents=True, exist_ok=True)
    for name, raw in files.items():
        dst = target / name
        if not dst.exists():
            dst.write_bytes(raw)
    return manifest


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=Path('data/lora_v02'))
    p.add_argument('--seed',type=int,default=20261123)
    p.add_argument('--per-domain',type=int,default=150)
    args=p.parse_args()
    if not 30 <= args.per_domain <= 300:
        p.error('per-domain must be between 30 and 300')
    result=build(args.output,args.seed,args.per_domain)
    print(json.dumps(result,indent=2,ensure_ascii=False))
