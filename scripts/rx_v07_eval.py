"""Evaluate local model weights with unrestricted generation; never invoke tools."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from time import perf_counter

from revolution_x.eval import parse_integer_answer
from revolution_x.sft import render_chat

ROUTES = {'direct','calc'}
NUMERIC = {'arabic-math','code-trace'}
CHOICE = {'bbh-logic','mmmlu-ar'}


def correct(row, prediction):
    expected = row['answer']
    text = prediction.strip()
    domain = row['domain']
    if domain == 'ifeval-slice':
        from rx_v07_ifeval import score
        return score(text, row['constraints'])
    if domain == 'mbpp-pure':
        from rx_v07_code import score
        return score(text, expected, row['tests'])
    if domain in NUMERIC:
        return parse_integer_answer(text) == int(expected)
    if domain in {'gsm8k','arabic-math-explained'}:
        match = re.search(r'(?im)^\s*\**(?:final(?: answer)?|answer)\**\s*:\s*\**\s*([+-]?[\d,]+(?:\.\d+)?)\**[.!]?\s*$', text)
        return bool(match and match[1].replace(',','') == expected)
    if domain == 'bbh-explained':
        match = re.search(r'(?im)^\s*\**(?:final(?: answer)?|answer)\**\s*:\s*\**\(?([A-C])\)?\**[.!]?\s*$', text)
        return bool(match and match[1].upper() == expected)
    if domain in CHOICE:
        match = re.fullmatch(r'\(?([A-D])\)?[. ]?', text)
        return bool(match and match[1] == expected)
    return text == expected


def evaluate(model_path, dataset, output, checkpoint=None, native_template=False, batch=4, selection=None):
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    from mlx_lm import batch_generate, load
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from mlx.utils import tree_flatten
    import mlx.core as mx

    if output.exists():
        raise FileExistsError(output)
    dataset_bytes = dataset.read_bytes()
    dataset_sha = sha256(dataset_bytes).hexdigest()
    weights_sha = sha256(checkpoint.read_bytes()).hexdigest() if checkpoint else None
    if dataset.name == 'test_qa.json':
        if selection is None:
            raise ValueError('Freeze a development candidate before reading confirmation cases')
        frozen = json.loads(selection.read_text())
        if (frozen.get('test_sha256') != dataset_sha or not frozen.get('checkpoint_sha256')
                or (weights_sha and weights_sha != frozen['checkpoint_sha256'])):
            raise ValueError('Confirmation fingerprint mismatch')
    rows = json.loads(dataset_bytes)
    if not rows or len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Nonempty distinct case IDs required')
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(2 * 2**30)
    start = perf_counter()
    model, tokenizer = load(str(model_path.resolve(strict=True)))
    if checkpoint:
        config = json.loads((checkpoint.parent/'adapter_config.json').read_text())
        model.freeze()
        linear_to_lora_layers(model, config['num_layers'], config['lora_parameters'])
        expected = dict(tree_flatten(model.trainable_parameters()))
        weights = mx.load(str(checkpoint))
        if set(expected) != set(weights) or any(weights[k].shape != v.shape for k,v in expected.items()):
            raise ValueError('Adapter tensor mismatch')
        model.load_weights(list(weights.items()), strict=False)
    model.eval()
    mx.eval(model.parameters())
    load_seconds = perf_counter()-start
    results, prompts = [], []
    tick = perf_counter()
    for i in range(0,len(rows),batch):
        cases = rows[i:i+batch]
        if native_template:
            tokens = [tokenizer.apply_chat_template(r['messages'], tokenize=True, return_dict=False,
                      add_generation_prompt=True, enable_thinking=False) for r in cases]
        else:
            tokens = [render_chat(tokenizer,r['messages'],add_generation_prompt=True) for r in cases]
        prompts.extend(tokens)
        limits = [256 if r['domain'] in {'gsm8k','mbpp-pure','bbh-explained','arabic-math-explained','ifeval-slice'} else 24 if r['domain']=='arabic-instruction' else 8 for r in cases]
        responses=batch_generate(model,tokenizer,tokens,max_tokens=limits,
                                 completion_batch_size=batch,prefill_batch_size=batch)
        for row, text in zip(cases,responses.texts,strict=True):
            results.append({k:row[k] for k in ('id','group','domain','question','answer')}
                           | {'prediction':text,'correct':correct(row,text)})
    totals=Counter(r['domain'] for r in results)
    hits=Counter(r['domain'] for r in results if r['correct'])
    report={'model_revision':model_path.resolve().name,'checkpoint_sha256':weights_sha,
            'dataset_sha256':dataset_sha,'prompt_sha256':sha256(json.dumps(prompts).encode()).hexdigest(),
            'batch':batch,'greedy':True,'native_template':native_template,'load_seconds':load_seconds,
            'seconds':perf_counter()-tick,'peak_mlx_bytes':mx.get_peak_memory(),
            'domains':{k:{'correct':hits[k],'n':v} for k,v in totals.items()},'items':results}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as file:
        json.dump(report,file,ensure_ascii=False,indent=2)
    print(output,report['domains'],round(report['seconds'],2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for flag in ('model','data','output'):
        p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--native-template',action='store_true')
    p.add_argument('--selection',type=Path)
    a=p.parse_args()
    import fcntl
    lock_path=Path('runtime/v07-metal.lock')
    lock_path.parent.mkdir(parents=True,exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        evaluate(a.model,a.data,a.output,a.checkpoint,a.native_template,selection=a.selection)
