#!/usr/bin/env python3
"""Bounded, offline MLX LoRA experiment with corrected supervision."""
from __future__ import annotations
import os
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import subprocess
import threading
import time
import numpy as np
import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.trainer import TrainingArgs, train, evaluate, iterate_batches
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm.tuner.utils import linear_to_lora_layers
from revolution_x.sft import EncodedDataset, assistant_loss, INSTRUCT_TEMPLATE
from revolution_x.resources import snapshot


def fixed_batches(*args, **kwargs):
    if not kwargs.get('loop', False):
        # Validation uses the whole split in a stable order, never random subsets.
        state = np.random.get_state()
        try:
            yield from iterate_batches(*args, **kwargs, seed=17505)
        finally:
            np.random.set_state(state)
    else:
        yield from iterate_batches(*args, **kwargs)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Guard(TrainingCallback):
    def __init__(self, output, baseline):
        self.output, self.baseline = output, baseline
        self.bad = 0
        self.stop = None
        self.history = []
        self.swap_start = snapshot()['host_swap_used_bytes']
        self.finished = threading.Event()
        self.monitor = threading.Thread(target=self.watch, daemon=True)
        self.monitor.start()

    def append(self, value):
        value['time_utc'] = datetime.now(timezone.utc).isoformat()
        with (self.output/'events.jsonl').open('a') as f:
            f.write(json.dumps(value)+'\n')

    def watch(self):
        with (self.output/'resources.jsonl').open('x') as f:
            while not self.finished.is_set():
                try:
                    value = {'seconds': time.monotonic(), **snapshot()}
                except Exception as exc:
                    self.stop = f'Resource monitor failed: {exc}'
                    self.append({'kind':'monitor_failure','error':self.stop})
                    return
                self.history.append(value)
                f.write(json.dumps(value)+'\n'); f.flush()
                if value['host_available_bytes'] < 2*2**30:
                    self.stop = 'Host available memory below 2GiB'
                if value['host_swap_used_bytes'] > self.swap_start + 2*2**30:
                    self.stop = 'Host swap increased by more than 2GiB'
                if value['rss_bytes'] > 14*2**30:
                    self.stop = 'Process RSS above 14GiB'
                self.finished.wait(2)

    def check(self, loss):
        if not math.isfinite(loss):
            self.stop = 'Nonfinite loss'
        if self.stop:
            raise RuntimeError(self.stop)

    def on_train_loss_report(self, info):
        self.append({'kind':'train', **info})
        self.check(info['train_loss'])

    def on_val_loss_report(self, info):
        self.append({'kind':'validation_before_next_update', **info})
        self.bad = self.bad + 1 if info['val_loss'] > self.baseline + 0.5 else 0
        if self.bad >= 2:
            self.stop = 'Validation NLL exceeded baseline +0.5 twice'
        self.check(info['val_loss'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--iters', type=int, default=40)
    p.add_argument('--save-every', type=int, default=20)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--batch', type=int, default=2)
    p.add_argument('--seed', type=int, default=505)
    p.add_argument('--accumulate', type=int, default=1)
    p.add_argument('--schedule', choices=('constant', 'cosine'), default='constant')
    p.add_argument('--native-template', action='store_true')
    a = p.parse_args()
    if not a.model.is_dir():
        raise ValueError('An existing LOCAL model snapshot is required')
    if not 1 <= a.iters <= 200 or not 0 < a.lr <= 5e-5 or not 1 <= a.layers <= 8:
        raise ValueError('Pilot bounds exceeded')
    if a.batch not in (1, 2) or a.save_every < 1 or a.iters % a.save_every:
        raise ValueError('Invalid batch/checkpoint interval')
    if not 1 <= a.accumulate <= 8 or a.save_every % a.accumulate:
        raise ValueError('Checkpoint interval must be a multiple of accumulation (1–8)')
    if snapshot()['host_available_bytes'] < 6*2**30:
        raise RuntimeError('Need 6GiB reclaimable memory before loading the model')
    a.output.mkdir(parents=True, exist_ok=False)
    mx.set_memory_limit(12*2**30)
    mx.set_cache_limit(2*2**30)
    random.seed(a.seed); np.random.seed(a.seed); mx.random.seed(a.seed)
    start_commit = subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()
    source_hashes = {str(p):digest(p) for p in (Path(__file__),Path('src/revolution_x/sft.py'))}
    t0 = time.perf_counter()
    model, tok = load(str(a.model))
    def read(name):
        return [json.loads(s) for s in (a.data/(name+'.jsonl')).read_text().splitlines() if s]
    train_data = EncodedDataset(read('train'), tok, native_template=a.native_template)
    valid_data = EncodedDataset(read('valid'), tok, native_template=a.native_template)
    template = tok.chat_template if a.native_template else INSTRUCT_TEMPLATE
    template_bytes = json.dumps(template,sort_keys=True).encode() if not isinstance(template,str) else template.encode()
    if len(valid_data) % a.batch:
        raise ValueError('Validation rows must be divisible by batch size; no rows may be dropped')
    # Deliberately do not open test.jsonl during training or model selection.
    base_loss = evaluate(model, valid_data, 1, -1, max_seq_length=512,
                         loss=assistant_loss, iterate_batches=fixed_batches)
    model.freeze()
    lora = {'rank':8, 'dropout':0.0, 'scale':20.0}
    linear_to_lora_layers(model, a.layers, lora)
    # MLX arrays are immutable; retain evaluated initial values before updates.
    initial = {k:mx.array(v) for k,v in tree_flatten(model.trainable_parameters())}
    mx.eval(initial)
    config = {'fine_tune_type':'lora', 'num_layers':a.layers, 'lora_parameters':lora,
        'model':str(a.model), 'data':str(a.data), 'batch_size':a.batch,
        'learning_rate':a.lr, 'iters':a.iters, 'seed':a.seed,
        'schedule':a.schedule, 'grad_accumulation_steps':a.accumulate,
        'optimizer_updates':a.iters // a.accumulate,
        'max_seq_length':512, 'mask_prompt':True, 'grad_checkpoint':True,
        'loss_implementation':'revolution_x.sft.assistant_loss: offset <= token_index < length',
        'chat_template':template, 'chat_template_sha256':hashlib.sha256(template_bytes).hexdigest(),
        'native_template':a.native_template,
        'full_validation':True, 'promoted':False}
    (a.output/'adapter_config.json').write_text(json.dumps(config, indent=2)+'\n')
    (a.output/'initial_adapter_sha256.json').write_text(json.dumps(
        {k:hashlib.sha256(np.array(v.astype(mx.float32)).tobytes()).hexdigest() for k,v in initial.items()}, indent=2)+'\n')
    guard = Guard(a.output, base_loss)
    args = TrainingArgs(batch_size=a.batch, iters=a.iters, val_batches=-1,
        steps_per_report=5, steps_per_eval=a.save_every, steps_per_save=a.save_every,
        max_seq_length=512, grad_checkpoint=True, adapter_file=a.output/'adapters.safetensors',
        clear_cache_threshold=2*2**30, grad_accumulation_steps=a.accumulate)
    status = 'completed'
    error = None
    final_loss = None
    try:
        lr = a.lr if a.schedule == 'constant' else optim.cosine_decay(
            a.lr, a.iters // a.accumulate, end=a.lr * 0.2)
        train(model, optim.Adam(learning_rate=lr), train_data, valid_data, args=args,
              loss=assistant_loss, iterate_batches=fixed_batches, training_callback=guard)
        final_loss = evaluate(model, valid_data, 1, -1, max_seq_length=512,
                             loss=assistant_loss, iterate_batches=fixed_batches)
    except Exception as exc:
        status = 'stopped'
        error = f'{type(exc).__name__}: {exc}'
        # Preserve recoverable weights, even for failed or rejected runs.
        mx.save_safetensors(str(a.output/'stopped_adapters.safetensors'),
                            dict(tree_flatten(model.trainable_parameters())))
    finally:
        guard.finished.set(); guard.monitor.join(timeout=3)
    after = dict(tree_flatten(model.trainable_parameters()))
    delta_squared = sum(float(mx.sum((after[k].astype(mx.float32)-v.astype(mx.float32))**2))
                        for k,v in initial.items())
    report = {'status':status, 'error':error, 'base_validation_nll':base_loss,
        'final_validation_nll':final_loss, 'wall_seconds':time.perf_counter()-t0,
        'peak_mlx_bytes':mx.get_peak_memory(), 'trainable_parameters':sum(v.size for v in initial.values()),
        'adapter_delta_l2':math.sqrt(delta_squared), 'weights_actually_changed':delta_squared > 0,
        'config':config, 'data_sha256':{s:digest(a.data/(s+'.jsonl')) for s in ('train','valid')},
        'git_commit_at_start':start_commit, 'source_sha256':source_hashes,
        'versions':{k:importlib.metadata.version(k) for k in ('mlx','mlx-lm','transformers','numpy')},
        'checkpoints':{f.name:digest(f) for f in sorted(a.output.glob('*adapters.safetensors'))},
        'resources':{'max_rss_bytes':max((x['rss_bytes'] for x in guard.history),default=None),
            'min_host_available_bytes':min((x['host_available_bytes'] for x in guard.history),default=None),
            'initial_swap_bytes':guard.swap_start,
            'max_swap_bytes':max((x['host_swap_used_bytes'] for x in guard.history),default=None)},
        'resume_note':'LoRA files contain weights only; optimizer state is not checkpointed by MLX-LM trainer. Use fresh independent seeds for new runs.',
        'promoted':False}
    (a.output/'experiment.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)
    if status != 'completed':
        raise SystemExit(3)


if __name__ == '__main__':
    main()
