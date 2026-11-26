"""Small immutable research artifacts and paired, group-aware statistics."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
import os
import tempfile
from pathlib import Path
import random
import subprocess


def file_sha256(path):
    checksum = sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(4 * 1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.partial', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as file:
            json.dump(value, file, ensure_ascii=False, indent=2)
            file.write('\n')
            file.flush()
            os.fsync(file.fileno())
        # Linking creates the final path atomically and refuses concurrent overwrite.
        os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def git_commit():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()


def read_jsonl(path):
    """JSON Lines uses LF records; Unicode line separators remain string data."""
    with Path(path).open(encoding='utf-8') as file:
        return [json.loads(line) for line in file if line.strip()]


def paired_comparison(base, candidate, seed=808, resamples=10000):
    if base['dataset_sha256'] != candidate['dataset_sha256']:
        raise ValueError('Different datasets cannot form a paired comparison')
    before = {row['id']: row for row in base['items']}
    after = {row['id']: row for row in candidate['items']}
    if before.keys() != after.keys() or not before:
        raise ValueError('Paired cases must match')
    groups = defaultdict(list)
    domains = defaultdict(lambda: {'base': 0, 'candidate': 0, 'n': 0})
    losses, gains = [], []
    for key, row in before.items():
        other = after[key]
        if (row['group'], row['domain']) != (other['group'], other['domain']):
            raise ValueError('Paired groups or domains differ')
        left, right = int(row['correct']), int(other['correct'])
        groups[row['group']].append(right - left)
        domain = domains[row['domain']]
        domain['base'] += left
        domain['candidate'] += right
        domain['n'] += 1
        if left > right:
            losses.append(key)
        if right > left:
            gains.append(key)
    samples = list(groups.values())
    rng = random.Random(seed)
    boot = []
    for _ in range(resamples):
        selected = rng.choices(samples, k=len(samples))
        boot.append(sum(sum(group) for group in selected) / sum(map(len, selected)))
    boot.sort()
    gain = (len(gains) - len(losses)) / len(before)
    return {
        'n': len(before), 'groups': len(groups), 'gain': gain,
        'grouped_ci95': [boot[int(0.025 * resamples)], boot[int(0.975 * resamples)]],
        'domains': dict(domains), 'lost_cases': losses, 'gained_cases': gains,
        'bootstrap_seed': seed, 'bootstrap_resamples': resamples,
    }
