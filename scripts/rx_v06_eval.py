#!/usr/bin/env python3
"""Paired unrestricted greedy decoding for v0.6. Tools are never invoked."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import time

from revolution_x.eval import normalize, parse_integer_answer
from revolution_x.llm import DEFAULT_SYSTEM
from revolution_x.sft import render_chat


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def paired(base, candidate):
    if base['protocol'] != candidate['protocol']:
        raise ValueError('Comparison protocols differ')
    old, new = base['items'], candidate['items']
    if [(r['id'], r['expected'], r['group']) for r in old] != [
        (r['id'], r['expected'], r['group']) for r in new
    ]:
        raise ValueError('Case IDs, groups or references differ')
    differences = defaultdict(list)
    losses, wins = [], []
    for a, b in zip(old, new):
        delta = int(b['correct']) - int(a['correct'])
        differences[a['group']].append(delta)
        if delta > 0:
            wins.append(a['id'])
        elif delta < 0:
            losses.append(a['id'])
    blocks = list(differences.values())
    rng = random.Random(2026)
    samples = []
    for _ in range(2000):
        chosen = rng.choices(blocks, k=len(blocks))
        samples.append(sum(map(sum, chosen)) / sum(map(len, chosen)))
    samples.sort()
    discordant = len(wins) + len(losses)
    return {
        'n': len(old), 'base': sum(r['correct'] for r in old),
        'candidate': sum(r['correct'] for r in new), 'wins': wins, 'losses': losses,
        'delta': (len(wins) - len(losses)) / len(old), 'groups': len(blocks),
        'paired_group_bootstrap_95': [samples[50], samples[1949]],
        'item_sign_p_descriptive': sum(math.comb(discordant, j)
            for j in range(len(wins), discordant + 1)) / 2**discordant,
    }


def run(args):
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    import mlx.core as mx
    from mlx_lm import load, batch_generate
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers

    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(2 * 2**30)
    model, tokenizer = load(str(args.model.resolve(strict=True)))
    if args.checkpoint:
        config = json.loads((args.checkpoint.parent / 'adapter_config.json').read_text())
        model.freeze()
        linear_to_lora_layers(model, config['num_layers'], config['lora_parameters'])
        expected = dict(tree_flatten(model.trainable_parameters()))
        weights = mx.load(str(args.checkpoint))
        if set(weights) != set(expected) or any(weights[k].shape != v.shape for k, v in expected.items()):
            raise ValueError('Checkpoint tensors differ from configured LoRA layout')
        model.load_weights(list(weights.items()), strict=False)
    model.eval()
    args.output.mkdir(parents=True, exist_ok=True)
    for item in args.suite:
        name, raw_path = item.split('=', 1)
        path = Path(raw_path)
        if name not in {'intent', 'final', 'python', 'retention', 'smoke', 'general'}:
            raise ValueError(f'Unknown suite: {name}')
        target = args.output / f'{name}.json'
        if target.exists():
            raise FileExistsError(target)
        if name == 'final':
            if not args.selection:
                raise ValueError('Final comparison requires a frozen selection')
            selection = json.loads(args.selection.read_text())
            if not selection.get('chosen') or not selection.get('checkpoint_sha256'):
                raise ValueError('Final split is reserved for a selected candidate comparison')
            if selection['final_sha256'] != fingerprint(path):
                raise ValueError('Final dataset changed after selection')
            if args.checkpoint and selection['checkpoint_sha256'] != fingerprint(args.checkpoint):
                raise ValueError('Checkpoint differs from frozen selection')
        rows = json.loads(path.read_text())
        if not rows or len({row['id'] for row in rows}) != len(rows):
            raise ValueError(f'Empty or duplicate case IDs: {name}')
        prompts = []
        for row in rows:
            messages = row.get('messages') or [
                {'role': 'system', 'content': DEFAULT_SYSTEM},
                {'role': 'user', 'content': row['question'] + '\nReply with only the final answer, no explanation.'},
            ]
            if args.native_template:
                prompt = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                    add_generation_prompt=True, enable_thinking=False)
            else:
                prompt = render_chat(tokenizer, messages, add_generation_prompt=True)
            prompts.append(prompt)
        limit = 8 if name in {'intent', 'final'} else 160
        protocol = {'model_revision': args.model.resolve().name, 'dataset_sha256': fingerprint(path),
                    'prompt_ids_sha256': sha256(json.dumps(prompts).encode()).hexdigest(),
                    'max_tokens': limit, 'batch': args.batch, 'temperature': 0}
        start = time.perf_counter()
        results = []
        for i in range(0, len(rows), args.batch):
            result = batch_generate(model, tokenizer, prompts[i:i+args.batch],
                max_tokens=limit, completion_batch_size=args.batch, prefill_batch_size=args.batch)
            for row, text in zip(rows[i:i+args.batch], result.texts, strict=True):
                expected, response = str(row['answer']), text.strip()
                integer = parse_integer_answer(expected)
                if name in {'intent', 'final'}:
                    correct = response == expected
                elif integer is not None:
                    correct = parse_integer_answer(response) == integer
                else:
                    correct = normalize(response) == normalize(expected)
                results.append({'id': row['id'], 'group': row.get('group', row.get('scenario', row['id'])),
                                'expected': expected, 'predicted': response, 'correct': correct})
        report = {'protocol': protocol, 'checkpoint_sha256': fingerprint(args.checkpoint) if args.checkpoint else None,
                  'wall_seconds': time.perf_counter()-start, 'mlx_peak_bytes_cumulative': mx.get_peak_memory(),
                  'items': results}
        with target.open('x') as file:
            json.dump(report, file, ensure_ascii=False, indent=2)
        print(f"{target}: {sum(r['correct'] for r in results)}/{len(rows)} in {report['wall_seconds']:.1f}s", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--suite', action='append', required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--native-template', action='store_true')
    parser.add_argument('--batch', type=int, choices=range(1, 9), default=4)
    run(parser.parse_args())
