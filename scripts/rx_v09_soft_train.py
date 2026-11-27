"""Bounded LoRA SFT/DPO with preservation, clipping, and optimizer checkpoints."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter

os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten, tree_map
from mlx_lm import load
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers

from revolution_x.research import file_sha256, git_commit, write_json, read_jsonl
from revolution_x.resources import snapshot
from revolution_x.preservation import reference_bins,reference_kl
from revolution_x.sft import assistant_loss, encode_chat, render_chat


def tensor_hashes(values):
    return {key: sha256(np.array(value.astype(mx.float32)).tobytes()).hexdigest()
            for key,value in values.items()}


def batch(item):
    tokens, offset = item
    return mx.array([tokens]), mx.array([[offset, len(tokens)]])


def log_probability(model, item):
    values, lengths = batch(item)
    logits = model(values[:, :-1]).astype(mx.float32)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    selected = mx.take_along_axis(logp, values[:, 1:, None], axis=-1).squeeze(-1)
    positions = mx.arange(1, values.shape[1])
    return mx.where(positions >= lengths[0, 0], selected[0], 0).sum()


def check_resources(initial):
    resources = snapshot()
    if resources['host_available_bytes'] < 2 * 2**30:
        raise RuntimeError('Host reclaimable memory below 2 GiB')
    if resources['host_swap_used_bytes'] > initial['host_swap_used_bytes'] + 2 * 2**30:
        raise RuntimeError('Swap increased by more than 2 GiB')
    if resources['rss_bytes'] > 14 * 2**30:
        raise RuntimeError('Process RSS exceeded 14 GiB')
    return resources


def validation_nll(model, items):
    weighted, tokens = 0.0, 0
    model.eval()
    for item in items:
        loss, count = assistant_loss(model, *batch(item))
        weighted += float(loss) * int(count)
        tokens += int(count)
    model.train()
    return weighted / tokens


def make_plan(rows, updates, accumulate, seed, curriculum):
    rng = random.Random(seed)
    by_domain = defaultdict(list)
    for index,row in enumerate(rows):
        by_domain[row['domain']].append(index)
    domains = sorted(by_domain)
    plan = []
    for index in range(updates * accumulate):
        domain = domains[index % len(domains)]
        available = by_domain[domain]
        if curriculum:
            fraction = 0.4 + 0.6 * min(1.0, index / max(1, updates * accumulate / 2))
            ordered = sorted(available, key=lambda i: rows[i].get('difficulty', 2))
            available = ordered[:max(1, math.ceil(len(ordered) * fraction))]
        plan.append(rng.choice(available))
    return plan


def save_checkpoint(output, step, model, optimizer, config, consumed_tokens):
    stem = output / f'step-{step:06}'
    weights = stem.with_suffix('.safetensors')
    if weights.exists():
        raise FileExistsError(weights)
    mx.save_safetensors(str(weights), dict(tree_flatten(model.trainable_parameters())))
    state = stem.with_suffix('.optimizer.safetensors')
    mx.save_safetensors(str(state), dict(tree_flatten(optimizer.state)))
    random_path = stem.with_suffix('.random.safetensors')
    mx.save_safetensors(str(random_path), {'state': mx.random.state[0]})
    write_json(stem.with_suffix('.state.json'), {
        'step': step, 'weights': weights.name, 'weights_sha256': file_sha256(weights),
        'optimizer': state.name, 'optimizer_sha256': file_sha256(state),
        'random': random_path.name, 'random_sha256': file_sha256(random_path),
        'config': config, 'consumed_tokens': consumed_tokens,
    })
    return weights


def main(args):
    initial_resources = snapshot()
    if initial_resources['host_available_bytes'] < 6 * 2**30:
        raise RuntimeError('Need 6 GiB reclaimable memory before loading')
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(2 * 2**30)
    mx.random.seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    source_hash = file_sha256(__file__)
    start_commit = git_commit()
    config = {key: value for key,value in vars(args).items()
              if key not in {'resume', 'output', 'stop_after'}}
    config = {key: str(value) if isinstance(value,Path) else value for key,value in config.items()}
    config.update(data_sha256=file_sha256(args.data / 'train.jsonl'),
        validation_sha256=file_sha256(args.data / 'valid.jsonl'), source_sha256=source_hash)
    config['replay_sha256'] = file_sha256(args.replay_data)
    config['preservation_helper_sha256']=file_sha256(Path('src/revolution_x/preservation.py'))
    if args.mode == 'dpo':
        config['preferences_sha256'] = file_sha256(args.data / 'preferences.json')
    if args.resume:
        state = json.loads(args.resume.read_text())
        if config != state['config']:
            raise ValueError('Resume config or data differs')
        for key in ('weights','optimizer','random'):
            if file_sha256(args.resume.parent / state[key]) != state[key+'_sha256']:
                raise ValueError('Resume artifact hash mismatch')
        if args.output != args.resume.parent:
            raise ValueError('Continue in the existing experiment directory')
        start_step = state['step']
        consumed_tokens = state['consumed_tokens']
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / 'run-config.json', config)
        start_step = 0
        consumed_tokens = 0
    tick = perf_counter()
    model, tokenizer = load(str(args.model))
    rows = read_jsonl(args.data / 'train.jsonl')
    primary_count=len(rows)
    replay_rows=read_jsonl(args.replay_data)
    if not replay_rows: raise ValueError('Empty replay pool')
    rows=rows+replay_rows
    train = [encode_chat(tokenizer,row['messages']) for row in rows]
    valid = [encode_chat(tokenizer,row['messages']) for row in read_jsonl(args.data / 'valid.jsonl')]
    total=args.updates*args.accumulate
    first=make_plan(rows[:primary_count],(total+1)//2,1,args.seed,args.curriculum)
    second=make_plan(replay_rows,total//2,1,args.seed+1,False)
    plan=[first[i//2] if i%2==0 else primary_count+second[i//2] for i in range(total)]
    # Cache a coarsened frozen-base distribution using training data only.
    anchors = []
    anchor_domains = []
    by_domain = defaultdict(list)
    for index,row in enumerate(rows):
        by_domain[row['domain']].append(index)
    if args.preserve:
        for domain in sorted(by_domain):
            count = 2 if args.anchor_mode == 'prompt' else 8
            for index in by_domain[domain][:count]:
                tokens, offset = train[index]
                if args.anchor_mode == 'prompt':
                    positions = [offset]
                else:
                    end = max(offset, len(tokens) - 3)
                    positions = sorted({offset + round((end-offset)*fraction) for fraction in (0, 1/3, 2/3, 1)})
                for position in positions:
                    prefix = mx.array([tokens[:position]])
                    logits = model(prefix)[0,-1].astype(mx.float32)
                    if args.anchor_mode == 'correct-tokens' and int(mx.argmax(logits)) != tokens[position]:
                        continue
                    probabilities = mx.softmax(logits)
                    ids = mx.argsort(probabilities)[-32:]
                    mass = probabilities[ids]
                    reference = mx.concatenate([mass, mx.maximum(1-mass.sum(), 1e-8)[None]])
                    mx.eval(ids,reference)
                    anchors.append((prefix,ids,mx.stop_gradient(reference)))
                    anchor_domains.append(domain)
        if not anchors:
            raise ValueError('No preservation anchors qualified')
    preferences = []
    if args.mode == 'dpo':
        for pair in json.loads((args.data / 'preferences.json').read_text()):
            chosen = encode_chat(tokenizer,pair['messages']+[{'role':'assistant','content':pair['chosen']}])
            rejected = encode_chat(tokenizer,pair['messages']+[{'role':'assistant','content':pair['rejected']}])
            reference = float(log_probability(model,chosen)-log_probability(model,rejected))
            preferences.append((chosen,rejected,reference))
        if not preferences:
            raise ValueError('Verified preference pairs required')
    soft_references={}
    model.eval()
    for item_index in range(primary_count,len(train)):
        values,lengths=batch(train[item_index])
        offset=train[item_index][1]
        logits=model(values[:,:-1])[0,offset-1:].astype(mx.float32)
        ids,distribution=reference_bins(logits)
        mx.eval(ids,distribution)
        soft_references[item_index]=(ids,distribution)
        check_resources(initial_resources)
    base_nll = validation_nll(model,valid)
    model.freeze()
    lora = {'rank': args.rank, 'scale': args.scale, 'dropout': 0.0,
            }
    if args.targets == 'attention':
        lora['keys'] = ['self_attn.q_proj', 'self_attn.v_proj']
    linear_to_lora_layers(model,args.layers,lora)
    initial = {key:mx.array(value) for key,value in tree_flatten(model.trainable_parameters())}
    mx.eval(initial)
    adapter_config = {'fine_tune_type':'lora','num_layers':args.layers,'lora_parameters':lora,
                      'native_template':False,'promoted':False}
    if not args.resume:
        write_json(args.output/'adapter_config.json',adapter_config)
        write_json(args.output/'initial-adapter-sha256.json',tensor_hashes(initial))
    else:
        model.load_weights(list(mx.load(str(args.resume.parent/state['weights'])).items()),strict=False)
    lr = optim.cosine_decay(args.lr,args.updates,end=args.lr*0.2)
    optimizer = optim.AdamW(learning_rate=lr,weight_decay=0.01)
    if args.resume:
        optimizer.state = tree_unflatten(list(mx.load(str(args.resume.parent/state['optimizer'])).items()))
        mx.random.state = [mx.load(str(args.resume.parent/state['random']))['state']]
    grad_checkpoint(model.layers[0])
    history = []
    status, error = 'completed', None
    bad_validation = 0
    resources = []

    def objective(current, tokens, lengths, anchor_index, pair_index, row_index):
        if args.mode == 'dpo':
            chosen,rejected,reference = preferences[pair_index]
            advantage = log_probability(current,chosen)-log_probability(current,rejected)-reference
            supervised = -nn.log_sigmoid(args.beta*advantage)
            count = mx.array(len(chosen[0])+len(rejected[0]))
        else:
            if row_index>=primary_count:
                ids,reference=soft_references[row_index]
                offset=train[row_index][1]
                logits=current(tokens[:,:-1])[0,offset-1:].astype(mx.float32)
                supervised=reference_kl(logits,ids,reference)
                count=mx.array(logits.shape[0])
            else:
                supervised,count = assistant_loss(current,tokens,lengths)
        if args.preserve:
            prefix,ids,reference = anchors[anchor_index]
            probabilities=mx.softmax(current(prefix)[0,-1].astype(mx.float32))
            mass=probabilities[ids]
            distribution=mx.concatenate([mass,mx.maximum(1-mass.sum(),1e-8)[None]])
            kl=mx.sum(reference*(mx.log(reference)-mx.log(mx.maximum(distribution,1e-8))))
            supervised=supervised+args.preserve*kl
        return supervised,count

    loss_and_grad = nn.value_and_grad(model,objective)
    last_step = start_step
    try:
        for update in range(start_step,args.updates):
            accumulated = None
            update_loss = 0.0
            for micro in range(args.accumulate):
                index = update*args.accumulate+micro
                item = train[plan[index]]
                (loss,count),gradient = loss_and_grad(model,*batch(item),index%max(1,len(anchors)),index%max(1,len(preferences)),plan[index])
                mx.eval(loss,gradient)
                value = float(loss)
                if not math.isfinite(value): raise RuntimeError('Nonfinite training loss')
                update_loss += value/args.accumulate
                consumed_tokens += len(item[0]) if args.mode=='sft' else int(count)
                gradient = tree_map(lambda x:x/args.accumulate,gradient)
                accumulated = gradient if accumulated is None else tree_map(lambda x,y:x+y,accumulated,gradient)
            clipped,norm = optim.clip_grad_norm(accumulated,args.clip)
            optimizer.update(model,clipped)
            mx.eval(model.parameters(),optimizer.state)
            last_step = update+1
            resource = check_resources(initial_resources)
            resources.append(resource)
            entry = {'step':last_step,'loss':update_loss,'gradient_norm':float(norm),
                     'tokens_consumed':consumed_tokens,'seconds':perf_counter()-tick,**resource}
            history.append(entry)
            with (args.output/'events.jsonl').open('a') as file: file.write(json.dumps(entry)+'\n')
            if last_step%args.save_every==0 or last_step==args.updates or last_step==args.stop_after:
                nll = validation_nll(model,valid)
                bad_validation = bad_validation+1 if nll>base_nll+0.5 else 0
                weights = save_checkpoint(args.output,last_step,model,optimizer,config,consumed_tokens)
                print(args.output.name,last_step,'loss',round(update_loss,4),'validation',round(nll,4),flush=True)
                if bad_validation>=2: raise RuntimeError('Validation NLL regression repeated')
            if args.stop_after and last_step>=args.stop_after:
                status='checkpointed';break
    except Exception as exc:
        status,error='stopped',f'{type(exc).__name__}: {exc}'
        mx.save_safetensors(str(args.output/f'stopped-{last_step:06}.safetensors'),dict(tree_flatten(model.trainable_parameters())))
    after=dict(tree_flatten(model.trainable_parameters()))
    delta=sum(float(mx.sum((after[key].astype(mx.float32)-value.astype(mx.float32))**2)) for key,value in initial.items())
    effective=0.0
    for key,a in after.items():
        if key.endswith('lora_a'):
            b=after[key[:-6]+'lora_b']
            effective+=float(mx.sum((a.T@a)*(b@b.T)))*args.scale**2
    report={
        'status':status,'error':error,'config':config,'git_commit_at_start':start_commit,
        'script_sha256':source_hash,'last_optimizer_step':last_step,'consumed_training_tokens':consumed_tokens,
        'base_validation_nll':base_nll,'final_validation_nll':validation_nll(model,valid),
        'trainable_parameters':sum(value.size for value in initial.values()),
        'adapter_delta_l2':math.sqrt(delta),'induced_weight_delta_frobenius':math.sqrt(max(0,effective)),
        'weights_actually_changed':delta>0,'final_adapter_sha256':tensor_hashes(after),
        'peak_mlx_bytes':mx.get_peak_memory(),'wall_seconds':perf_counter()-tick,
        'resources_initial':initial_resources,'resources_final':snapshot(),
        'resource_peaks':{key:max(row[key] for row in resources) for key in ('rss_bytes','host_swap_used_bytes')} if resources else {},
        'min_host_available_bytes':min((row['host_available_bytes'] for row in resources),default=None),
        'versions':{key:importlib.metadata.version(key) for key in ('mlx','mlx-lm','numpy','transformers')},
        'checkpoint_sha256':{p.name:file_sha256(p) for p in args.output.glob('step-*.safetensors')},
        'resumed_from_step':start_step,'preservation_anchor_count':len(anchors),
        'soft_replay_sequences':len(soft_references),'soft_replay_token_positions':sum(ref.shape[0] for _,ref in soft_references.values()),
        'soft_replay_bins':33,
        'preservation_anchor_domains':dict(Counter(anchor_domains)),
        'preservation_reference_positions':args.anchor_mode,'promoted':False,
    }
    write_json(args.output/f'experiment-through-{last_step:06}.json',report)
    print({key:report[key] for key in ('status','error','adapter_delta_l2','trainable_parameters','wall_seconds','peak_mlx_bytes')},flush=True)
    if status=='stopped': raise SystemExit(3)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for flag in ('model','data','output'): p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--replay-data',type=Path,required=True)
    p.add_argument('--mode',choices=('sft','dpo'),default='sft')
    p.add_argument('--targets',choices=('attention','all'),default='attention')
    p.add_argument('--anchor-mode',choices=('prompt','correct-tokens'),default='prompt')
    p.add_argument('--seed',type=int,default=808)
    p.add_argument('--updates',type=int,default=80)
    p.add_argument('--save-every',type=int,default=40)
    p.add_argument('--accumulate',type=int,default=2)
    p.add_argument('--layers',type=int,default=4)
    p.add_argument('--rank',type=int,default=8)
    p.add_argument('--scale',type=float,default=8.0)
    p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--clip',type=float,default=1.0)
    p.add_argument('--preserve',type=float,default=0.2)
    p.add_argument('--beta',type=float,default=0.1)
    p.add_argument('--curriculum',action='store_true')
    p.add_argument('--resume',type=Path)
    p.add_argument('--stop-after',type=int)
    a=p.parse_args()
    if (not 1<=a.updates<=200 or not 1<=a.layers<=8 or not 1<=a.accumulate<=4
        or a.rank not in (4,8,16) or not 0<a.lr<=3e-5 or not 0<a.scale<=32 or not 0<=a.preserve<=1
        or not 1<=a.save_every<=200 or not 0<a.clip<=10 or not 0<a.beta<=2
        or (a.stop_after is not None and not 1<=a.stop_after<=a.updates)):
        p.error('Local experiment bounds exceeded')
    if a.mode!='sft':p.error('Soft replay is an SFT intervention')
    import fcntl
    lock=Path('runtime/v08/metal.lock')
    lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as file:
        fcntl.flock(file,fcntl.LOCK_EX)
        main(a)
