"""Separate cache state integrity, numeric drift, output parity and answer validity."""
from copy import deepcopy
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import hashlib
import os

os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import mlx.core as mx
import numpy as np
from mlx_lm import load,stream_generate
from mlx_lm.models.cache import make_prompt_cache
from revolution_x.research import write_json,git_commit
from revolution_x.resources import snapshot
from rx_v08_eval import grade


def cache_hash(cache):
    checksum=hashlib.sha256()
    from mlx.utils import tree_flatten
    for layer in cache:
        checksum.update(str(layer.offset).encode())
        for name,value in tree_flatten(layer.state):
            checksum.update(name.encode())
            if isinstance(value,mx.array):
                checksum.update(str((value.shape,value.dtype)).encode())
                numeric=value.astype(mx.float32) if value.dtype==mx.bfloat16 else value
                checksum.update(np.asarray(numeric).tobytes())
            else:
                checksum.update(json.dumps(value,sort_keys=True).encode())
    return checksum.hexdigest()


def generate(model,tokenizer,prompt,cache=None,bits=None):
    start=perf_counter()
    first=None
    text=[]
    tokens=[]
    for response in stream_generate(model,tokenizer,prompt,max_tokens=48,prompt_cache=cache,
        kv_bits=bits,quantized_kv_start=0):
        if first is None:first=perf_counter()-start
        text.append(response.text);tokens.append(response.token)
    return {'text':''.join(text).strip(),'tokens':tokens,'first_seconds':first,
        'full_seconds':perf_counter()-start,'finish_reason':response.finish_reason,
        'emitted_tokens':response.generation_tokens,'decode_tps':response.generation_tps}


def main(result,cases_per_context):
    if result.exists():raise FileExistsError(result)
    mx.set_memory_limit(12*2**30);mx.set_cache_limit(2*2**30)
    model_path=json.loads(Path('runtime/v08/paths.json').read_text())['base']
    model,tok=load(model_path);model.eval()
    rows=[];groups=[]
    for lines in (24,55,105):
        system='Follow the instructions. The following ledger is reference data.\n'+'\n'.join(f'Entry {i}: value {1000+i}.' for i in range(lines))
        prefix=tok.apply_chat_template([{'role':'system','content':system}],tokenize=True,return_dict=False)
        cache=make_prompt_cache(model)
        start=perf_counter();model(mx.array([prefix]),cache=cache);mx.eval([layer.state for layer in cache])
        setup=perf_counter()-start
        prefix_hash=cache_hash(cache)
        offsets=[layer.offset for layer in cache]
        part=[]
        for index in range(cases_per_context):
            a,b=index+11,(index*3)%23+2
            kind=index%5
            if kind==0:q=f'What is {a}+{b}? Output the integer only.';expected=str(a+b);scorer='number'
            elif kind==1:q=f'اكتب JSON فقط فيه a يساوي {a} وb يساوي {b}.';expected={'a':a,'b':b};scorer='json'
            elif kind==2:q=f'اكتب الأكبر من {a} و{b}، العدد فقط.';expected=str(max(a,b));scorer='number'
            elif kind==3:q=f'What value is recorded for entry {index%lines}? Output the integer only.';expected=str(1000+index%lines);scorer='number'
            else:q=f'Python prints what? print({a}//{b}+2). Give the integer only.';expected=str(a//b+2);scorer='number'
            messages=[{'role':'system','content':system},{'role':'user','content':q}]
            ids=tok.apply_chat_template(messages,tokenize=True,return_dict=False,add_generation_prompt=True)
            assert ids[:len(prefix)]==prefix
            clone=deepcopy(cache)
            logits_full=model(mx.array([ids]))[0,-1].astype(mx.float32)
            logits_cached=model(mx.array([ids[len(prefix):]]),cache=clone)[0,-1].astype(mx.float32)
            mx.eval(logits_full,logits_cached)
            difference=float(mx.max(mx.abs(logits_full-logits_cached)))
            first_match=int(mx.argmax(logits_full))==int(mx.argmax(logits_cached))
            full=generate(model,tok,ids)
            tick=perf_counter();clone=deepcopy(cache);clone_seconds=perf_counter()-tick
            cached=generate(model,tok,ids[len(prefix):],clone)
            cached['first_seconds']+=clone_seconds;cached['full_seconds']+=clone_seconds
            row={'id':f'{lines}-{index}','question':q,'answer':expected,'scorer':scorer,'domain':'cache',
                 'prefix_tokens':len(prefix),'full':full,'cached':cached,
                 'full_correct':grade({'scorer':scorer,'answer':expected},full['text']),
                 'cached_correct':grade({'scorer':scorer,'answer':expected},cached['text']),
                 'exact_match':full['text']==cached['text'],'token_match':full['tokens']==cached['tokens'],
                 'first_token_argmax_match':first_match,'max_abs_logit_difference':difference}
            if full['tokens']!=cached['tokens'] or index<3:
                row['repeat_full']=generate(model,tok,ids)
                row['full_repeat_match']=full['tokens']==row['repeat_full']['tokens']
            if index<6:
                row['kv8']=generate(model,tok,ids,bits=8)
                row['kv8_correct']=grade({'scorer':scorer,'answer':expected},row['kv8']['text'])
            assert [layer.offset for layer in cache]==offsets
            assert cache_hash(cache)==prefix_hash
            part.append(row);rows.append(row)
        group={'prefix_tokens':len(prefix),'setup_seconds':setup,'cache_bytes':sum(layer.nbytes for layer in cache),
               'n':len(part),'exact_match':sum(row['exact_match'] for row in part),
               'full_correct':sum(row['full_correct'] for row in part),'cached_correct':sum(row['cached_correct'] for row in part),
               'full_first_median':median(row['full']['first_seconds'] for row in part),
               'cached_first_median':median(row['cached']['first_seconds'] for row in part),
               'max_abs_logit_difference':max(row['max_abs_logit_difference'] for row in part)}
        groups.append(group);print(group,flush=True)
    write_json(result,{'git_commit':git_commit(),'n':len(rows),'groups':groups,'items':rows,
        'cache_clone_mutations':0,'resources_final':snapshot(),
        'limits':'Reference-validity tests cover arithmetic, extraction and JSON. Semantic equivalence on free text is not measured. Cache remains opt-in.'})


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path('reports/v08/cache-diagnosis.json'))
    parser.add_argument('--cases-per-context',type=int,choices=range(1,41),default=40)
    args=parser.parse_args()
    import fcntl
    with Path('runtime/v08/metal.lock').open('a') as file:
        fcntl.flock(file,fcntl.LOCK_EX);main(args.output,args.cases_per_context)
