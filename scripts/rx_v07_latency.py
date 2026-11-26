"""Compare isolated first-token latency and throughput on the same public prompts."""
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

from revolution_x.sft import render_chat


def measure(model_path, data, destination, *, native=False):
    import mlx.core as mx
    from mlx_lm import load, stream_generate

    if destination.exists():
        raise FileExistsError(destination)
    counts = Counter()
    rows = []
    for row in json.loads(data.read_text()):
        if counts[row['domain']] < 4:
            counts[row['domain']] += 1
            rows.append(row)
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(2 * 2**30)
    start = perf_counter()
    model, tokenizer = load(str(model_path.resolve(strict=True)))
    mx.eval(model.parameters())
    load_seconds = perf_counter() - start

    def prompt(row):
        messages = row['messages']
        if native:
            return tokenizer.apply_chat_template(
                messages, tokenize=True, return_dict=False,
                add_generation_prompt=True, enable_thinking=False,
            )
        return render_chat(tokenizer, messages, add_generation_prompt=True)

    # Warm the same local kernel path before reporting the isolated samples.
    list(stream_generate(model, tokenizer, prompt(rows[0]), max_tokens=4))
    measurements = []
    for row in rows:
        tokens = prompt(row)
        mx.reset_peak_memory()
        start = perf_counter()
        first = None
        final = None
        for response in stream_generate(model, tokenizer, tokens, max_tokens=24):
            if first is None:
                first = perf_counter() - start
            final = response
        if final is None:
            raise RuntimeError(f"Empty generation stream for {row['id']}")
        measurements.append({
            'id': row['id'], 'domain': row['domain'], 'prompt_tokens': len(tokens),
            'emitted_tokens': final.generation_tokens,
            'first_seconds': first, 'full_seconds': perf_counter() - start,
            'prefill_tps': final.prompt_tps, 'decode_tps': final.generation_tps,
            'peak_mlx_bytes': mx.get_peak_memory(),
        })
    summary = {
        key: median(row[key] for row in measurements)
        for key in ('first_seconds', 'full_seconds', 'decode_tps', 'prefill_tps',
                    'emitted_tokens', 'peak_mlx_bytes')
    }
    payload = {
        'revision': model_path.resolve().name, 'native_template': native,
        'load_seconds': load_seconds, 'max_new_tokens': 24, 'n': len(rows),
        'median': summary, 'samples': measurements,
    }
    with destination.open('x') as file:
        json.dump(payload, file, indent=2)
    print(destination, summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'data', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--native-template', action='store_true')
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    lock_path = Path('runtime/v07-metal.lock')
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        measure(args.model, args.data, args.output, native=args.native_template)
