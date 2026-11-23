#!/usr/bin/env python3
"""Measure the installed MLX-LM masking issue on the frozen v0.4 data."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.tuner.datasets import ChatDataset
from mlx_lm.tuner.trainer import iterate_batches, default_loss
from revolution_x.sft import assistant_loss, encode_chat


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    model, tok = load(a.model)
    raw = a.source.read_bytes()
    rows = [json.loads(s) for s in raw.splitlines()]
    ds = ChatDataset(rows, tok, mask_prompt=True)
    enc = [ds.process(r) for r in rows]
    alignment = [encode_chat(tok, r['messages']) == e for r, e in zip(rows, enc)]
    fixed_enc = [encode_chat(tok, r['messages']) for r in rows]
    measurements = []
    np.random.seed(0)
    for i, (batch, lengths) in enumerate(iterate_batches(enc, 1, 512)):
        if i >= 12:
            break
        logits = model(batch[:, :-1])
        ce = nn.losses.cross_entropy(logits, batch[:, 1:])
        pos = mx.arange(1, batch.shape[1])
        good = (pos >= lengths[:, 0:1]) & (pos < lengths[:, 1:])
        bad = (pos >= lengths[:, 0:1]) & (pos <= lengths[:, 1:])
        mx.eval(ce, lengths, batch)
        offset, length = map(int, lengths[0].tolist())
        measurements.append({'offset': offset, 'length': length,
            'supervised_text': tok.decode(batch[0, offset:length].tolist()),
            'legacy_loss': float((ce * bad).sum() / bad.sum()),
            'corrected_loss': float((ce * good).sum() / good.sum()),
            'legacy_target_tokens': int(bad.sum()), 'correct_target_tokens': int(good.sum()),
            'extra_target_id': int(batch[0, length]) if length < batch.shape[1] else None,
            'extra_target_text': tok.decode([int(batch[0, length])]) if length < batch.shape[1] else None})
    fully_fixed = []
    np.random.seed(0)
    for i, (batch, lengths) in enumerate(iterate_batches(fixed_enc, 1, 512)):
        if i >= 12:
            break
        value, ntokens = assistant_loss(model, batch, lengths)
        fully_fixed.append({'loss': float(value), 'tokens': int(ntokens),
            'supervised_text': tok.decode(batch[0, int(lengths[0,0]):int(lengths[0,1])].tolist())})
    report = {'source_sha256': hashlib.sha256(raw).hexdigest(),
        'versions': {k: importlib.metadata.version(k) for k in ('mlx', 'mlx-lm', 'transformers')},
        'rows': len(rows), 'legacy_matches_upstream_instruct': sum(alignment),
        'min_length': min(len(e[0]) for e in enc), 'max_length': max(len(e[0]) for e in enc),
        'measurements': measurements,
        'mean_legacy_loss': sum(x['legacy_loss'] for x in measurements)/len(measurements),
        'mean_corrected_loss': sum(x['corrected_loss'] for x in measurements)/len(measurements),
        'fully_fixed_measurements': fully_fixed,
        'mean_fixed_template_and_mask_loss': sum(x['loss'] for x in fully_fixed)/len(fully_fixed),
        'peak_mlx_bytes': mx.get_peak_memory()}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
