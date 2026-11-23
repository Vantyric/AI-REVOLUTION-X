#!/usr/bin/env python3
"""Paired offline evaluation. No tool execution, no training, no promotion."""
from __future__ import annotations
import os
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx.utils import tree_flatten
from revolution_x.llm import DEFAULT_SYSTEM
from revolution_x.eval import parse_integer_answer, normalize
from revolution_x.sft import render_chat, INSTRUCT_TEMPLATE, EncodedDataset, assistant_loss


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cases(path, legacy):
    rows = json.loads(path.read_text())
    for r in rows:
        question = r['question'] + ('\nReply with only the final answer, no explanation.' if legacy else '')
        r['eval_messages'] = ([{'role':'system','content':DEFAULT_SYSTEM},
                              {'role':'user','content':question}] if legacy else r['messages'])
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Empty dataset or duplicate IDs')
    return rows


def evaluate_suite(model, tokenizer, model_path, checkpoint, data, target, legacy):
    if target.exists():
        old = json.loads(target.read_text())
        if (old['dataset_sha256'] != digest(data) or old['metadata']['adapter_sha256'] !=
            (digest(checkpoint) if checkpoint else None)):
            raise ValueError('Existing report has a different fingerprint')
        return old
    rows = cases(data, legacy)
    start = time.perf_counter()
    items, prompts = [], hashlib.sha256()
    sampler = make_sampler(temp=0)
    model.eval()
    nll = None
    if not legacy:
        from mlx_lm.tuner.trainer import evaluate as evaluate_nll
        ds = EncodedDataset([{'messages':r['eval_messages']+[{'role':'assistant','content':str(r['answer'])}]} for r in rows], tokenizer)
        import numpy as np
        np.random.seed(17505)
        nll = evaluate_nll(model,ds,1,-1,max_seq_length=512,loss=assistant_loss)
    for i,r in enumerate(rows):
        prompt = render_chat(tokenizer, r['eval_messages'], tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        prompts.update(json.dumps(prompt_ids).encode()+b'\n')
        mx.random.seed(505)
        tick = time.perf_counter()
        answer = generate(model, tokenizer, prompt=prompt_ids, sampler=sampler, max_tokens=160, verbose=False).strip()
        expected = str(r['answer'])
        parsed = parse_integer_answer(expected)
        correct = (parse_integer_answer(answer) == parsed if parsed is not None
                   else normalize(answer) == normalize(expected))
        items.append({'id':r['id'], 'question':r['question'], 'expected':expected,
            'predicted':answer, 'correct':correct, 'latency_seconds':time.perf_counter()-tick,
            'invalid':not answer or '<tool_call' in answer or '<think>' in answer})
        if (i+1) % 40 == 0 or i+1 == len(rows):
            print(f'{target.name}: {i+1}/{len(rows)}, correct={sum(x["correct"] for x in items)}', flush=True)
        mx.clear_cache()
    report = {'timestamp_utc':datetime.now(timezone.utc).isoformat(), 'model_id':str(model_path),
        'dataset_sha256':digest(data), 'prompt_tokens_sha256':prompts.hexdigest(),
        'metadata':{'temperature':0, 'seed':505, 'max_tokens':160, 'legacy_suffix':legacy,
            'chat_template_sha256':hashlib.sha256(INSTRUCT_TEMPLATE.encode()).hexdigest(),
            'adapter':str(checkpoint) if checkpoint else None,
            'adapter_sha256':digest(checkpoint) if checkpoint else None},
        'n':len(rows), 'accuracy':sum(x['correct'] for x in items)/len(rows), 'assistant_validation_nll':nll,
        'wall_seconds':time.perf_counter()-start, 'peak_mlx_bytes':mx.get_peak_memory(), 'items':items}
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, action='append', default=[])
    p.add_argument('--final-test', action='store_true')
    p.add_argument('--selection',type=Path)
    a = p.parse_args()
    if not a.model.is_dir():
        raise ValueError('Local model directory required')
    if a.final_test:
        if a.selection is None or len(a.checkpoint)!=1:
            raise ValueError('Final test requires one checkpoint and a frozen --selection')
        frozen=json.loads(a.selection.read_text())
        if not frozen.get('checkpoint') or Path(frozen['checkpoint']).resolve()!=a.checkpoint[0].resolve():
            raise ValueError('Checkpoint was not frozen by development selection')
        if digest(a.checkpoint[0])!=frozen['checkpoint_sha256']:
            raise ValueError('Selected checkpoint changed')
    a.output.mkdir(parents=True, exist_ok=True)
    mx.set_memory_limit(12*2**30); mx.set_cache_limit(2*2**30)
    suites = ({'final':(Path('data/lora_v05/test_qa.json'),False)} if a.final_test else {
        'dev':(Path('data/lora_v05/valid_qa.json'),False),
        'legacy_python':(Path('data/lora_v04_pilot/valid_qa.json'),True),
        'retention':(Path('data/lora_v03_pilot/valid_qa.json'),True),
        'smoke':(Path('data/eval_smoke.json'),True)})
    model, tok = load(str(a.model))
    for name,(data,legacy) in suites.items():
        evaluate_suite(model,tok,a.model,None,data,a.output/f'base-{name}.json',legacy)
    del model; mx.clear_cache()
    for checkpoint in a.checkpoint:
        config = json.loads((checkpoint.parent/'adapter_config.json').read_text())
        model, tok = load(str(a.model))
        model.freeze()
        linear_to_lora_layers(model,config['num_layers'],config['lora_parameters'])
        weights = mx.load(str(checkpoint))
        expected = dict(tree_flatten(model.trainable_parameters()))
        if set(weights) != set(expected) or any(weights[k].shape != v.shape for k,v in expected.items()):
            raise ValueError('Checkpoint tensor names/shapes differ from configured LoRA')
        model.load_weights(list(weights.items()), strict=False)
        tag = checkpoint.parent.name+'-'+checkpoint.stem
        for name,(data,legacy) in suites.items():
            evaluate_suite(model,tok,a.model,checkpoint,data,a.output/f'{tag}-{name}.json',legacy)
        del model, weights; mx.clear_cache()


if __name__ == '__main__':
    main()
