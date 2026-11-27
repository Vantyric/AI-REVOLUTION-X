"""Resumable local weight-only generation with explicit token-budget accounting."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
from time import perf_counter

from revolution_x.research import file_sha256, git_commit, write_json
from rx_v07_eval import correct as legacy_correct

DIGITS = str.maketrans('٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹', '01234567890123456789')


def grade(row, prediction):
    text = prediction.strip()
    kind = row.get('scorer')
    if kind == 'code':
        from rx_v09_code import score
        return score(text, row['answer'], row['tests'])
    if kind == 'number':
        text = text.translate(DIGITS).replace(',', '')
        match = re.findall(r'(?im)^\s*\**(?:Final(?: answer)?|Answer|الجواب|النتيجة)\s*[:：]\s*\**([+-]?\d+(?:\.\d+)?)\**\s*[.!]?\s*$', text)
        extracted = match[-1] if match else text.rstrip('.!')
        return extracted == str(row['answer'])
    if kind == 'json':
        try:
            value = json.loads(text)
            return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) == json.dumps(row['answer'], sort_keys=True, ensure_ascii=False, allow_nan=False)
        except (ValueError, TypeError):
            return False
    if kind == 'choice':
        marked = re.findall(r'(?im)^\s*(?:Final|Answer)\s*:\s*\(?([A-D])\)?\s*\.?\s*$', text)
        return (marked[-1] if marked else text.strip('(). ')) == row['answer']
    if kind == 'exact':
        return text == row['answer']
    return legacy_correct(row, text)


def limits(row, maximum):
    # Every model receives the same per-case allowance, decided before inference.
    if row['domain'] in {'direct', 'calc'}:
        return 64
    if row.get('scorer') in {'exact', 'json'}:
        return 192
    return maximum


def evaluate(args):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm import batch_generate, load
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from revolution_x.resources import snapshot

    if args.output.exists():
        raise FileExistsError(args.output)
    data_sha = file_sha256(args.data)
    checkpoint_sha = file_sha256(args.checkpoint) if args.checkpoint else None
    if args.data.stem in {'confirmation', 'final_locked'}:
        if not args.selection:
            raise ValueError('A frozen development selection is required')
        selection = json.loads(args.selection.read_text())
        if not selection.get('chosen'):
            raise ValueError('An eligible development checkpoint is required')
        if selection[args.data.stem + '_sha256'] != data_sha:
            raise ValueError('Sealed dataset mismatch')
        if checkpoint_sha and selection['checkpoint_sha256'] != checkpoint_sha:
            raise ValueError('Frozen checkpoint mismatch')
        if args.data.stem == 'final_locked' and not selection.get('passes_confirmation'):
            raise ValueError('Final test requires a passed independent confirmation')
    config = {
        'model_revision': args.model.resolve().name, 'checkpoint_sha256': checkpoint_sha,
        'dataset_sha256': data_sha, 'max_new_tokens': args.max_tokens, 'batch': args.batch,
        'official_template': True, 'enable_thinking': False, 'greedy': True,
        'script_sha256': file_sha256(__file__), 'git_commit': git_commit(),
        'code_scorer_sha256': file_sha256(Path(__file__).with_name('rx_v09_code.py')),
    }
    journal = args.output.with_suffix('.progress.jsonl')
    header = args.output.with_suffix('.config.json')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if header.exists():
        previous = json.loads(header.read_text())
        if previous != config:
            raise ValueError('Resume configuration changed')
    else:
        write_json(header, config)
    rows = json.loads(args.data.read_text())
    if len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Repeated case IDs')
    completed = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    if [r['id'] for r in completed] != [r['id'] for r in rows[:len(completed)]]:
        raise ValueError('Resume case order changed')
    initial = snapshot()
    if initial['host_available_bytes'] < 6 * 2**30:
        raise RuntimeError('Insufficient reclaimable host memory')
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(2 * 2**30)
    tick = perf_counter()
    model, tokenizer = load(str(args.model))
    if args.checkpoint:
        adapter = json.loads((args.checkpoint.parent / 'adapter_config.json').read_text())
        model.freeze()
        linear_to_lora_layers(model, adapter['num_layers'], adapter['lora_parameters'])
        expected = dict(tree_flatten(model.trainable_parameters()))
        actual = mx.load(str(args.checkpoint))
        if expected.keys() != actual.keys() or any(expected[k].shape != actual[k].shape for k in expected):
            raise ValueError('Checkpoint tensor mismatch')
        model.load_weights(list(actual.items()), strict=False)
    model.eval()
    mx.eval(model.parameters())
    load_seconds = perf_counter() - tick
    start = perf_counter()
    for index in range(len(completed), len(rows), args.batch):
        cases = rows[index:index + args.batch]
        prompts = [tokenizer.apply_chat_template(row['messages'], tokenize=True,
                   return_dict=False, add_generation_prompt=True, enable_thinking=False) for row in cases]
        budgets = [limits(row, args.max_tokens) for row in cases]
        tick = perf_counter()
        responses = batch_generate(model, tokenizer, prompts, max_tokens=budgets,
            completion_batch_size=args.batch, prefill_batch_size=args.batch, return_token_ids=True)
        elapsed = perf_counter() - tick
        with journal.open('a') as file:
            for row, text, ids, budget in zip(cases, responses.texts, responses.token_ids, budgets, strict=True):
                item = {key: row[key] for key in ('id', 'group', 'domain', 'question', 'answer')}
                item.update(prediction=text, correct=grade(row, text), emitted_tokens=len(ids),
                    token_budget=budget, budget_exhausted=len(ids) >= budget,
                    strict_format=text.strip() == str(row['answer']), batch_seconds=elapsed / len(cases),
                    tokens=ids, peak_mlx_bytes=mx.get_peak_memory())
                file.write(json.dumps(item, ensure_ascii=False) + '\n')
                completed.append(item)
        resources = snapshot()
        if (resources['host_available_bytes'] < 2 * 2**30
                or resources['host_swap_used_bytes'] > initial['host_swap_used_bytes'] + 2 * 2**30):
            raise RuntimeError('Resource stop. The generation journal can be resumed.')
        if index % 20 == 0:
            print(args.output.name, len(completed), '/', len(rows), flush=True)
    totals = Counter(row['domain'] for row in completed)
    hits = Counter(row['domain'] for row in completed if row['correct'])
    output = config | {
        'load_seconds': load_seconds, 'this_session_seconds': perf_counter() - start,
        'generation_seconds': sum(row['batch_seconds'] for row in completed),
        'peak_mlx_bytes': max(row['peak_mlx_bytes'] for row in completed),
        'budget_exhausted': sum(row['budget_exhausted'] for row in completed),
        'domains': {name: {'correct': hits[name], 'n': count} for name, count in totals.items()},
        'resources_initial': initial, 'resources_final': snapshot(), 'items': completed,
    }
    write_json(args.output, output)
    print(args.output, output['domains'], 'budget_exhausted', output['budget_exhausted'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for flag in ('model', 'data', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--max-tokens', type=int, default=1024)
    parser.add_argument('--batch', type=int, choices=(1, 2, 4), default=2)
    args = parser.parse_args()
    if not 64 <= args.max_tokens <= 2048:
        parser.error('The experimental token budget must be between 64 and 2048')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    import fcntl
    lock = Path('runtime/v08/metal.lock')
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a') as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        evaluate(args)
