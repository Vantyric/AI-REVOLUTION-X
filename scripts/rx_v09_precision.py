"""Fresh three-way native/full-Float32/reused-Float32 comparison."""
from copy import deepcopy
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from revolution_x.research import write_json,file_sha256,git_commit
from revolution_x.resources import snapshot
from rx_v08_cache_diagnose import generate,cache_hash
from rx_v09_eval import grade
from rx_v09_train import check_resources


def cases():
    rows=[]
    for lines in (12,40,90,160):
        system='Follow the output format. Reference ledger:\n'+'\n'.join(f'Record {i}: {251+19*i}.' for i in range(lines))
        for index in range(12):
            a,b=73+index*11,5+index
            if index%3==0:q=f'Compute {a} - {b} + 7. Output only the integer.';answer=str(a-b+7);scorer='number'
            elif index%3==1:q=f'أعط JSON فقط بالمفتاح result لقيمة {a}+{b}.';answer={'result':a+b};scorer='json'
            else:
                entry=(index*13+7)%lines
                q=f'What integer is stored at record {entry}? Output only that integer.';answer=str(251+19*entry);scorer='number'
            rows.append({'id':f'precision-{lines}-{index}','lines':lines,'system':system,'question':q,'answer':answer,'scorer':scorer})
    return rows


def main():
    output=Path('reports/v09/native-float32.json')
    if output.exists():raise FileExistsError(output)
    rows=cases();write_json('runtime/v09/precision-cases.json',rows)
    initial=snapshot()
    if initial['host_available_bytes']<6*2**30:raise RuntimeError('Insufficient reclaimable memory')
    mx.set_memory_limit(12*2**30);mx.set_cache_limit(2*2**30)
    path=json.loads(Path('runtime/v08/paths.json').read_text())['base']
    tick=perf_counter();model,tok=load(path);model.eval();load_seconds=perf_counter()-tick
    results=[];observations=[]
    journal=Path('reports/v09/native-float32.progress.jsonl')
    with journal.open('x') as file:
        for precision in ('native','float32'):
            if precision=='float32':model.set_dtype(mx.float32);mx.eval(model.parameters())
            mx.clear_cache();mx.reset_peak_memory()
            cache=None;previous_lines=None
            for row in rows:
                check_resources(initial)
                ids=tok.apply_chat_template([{'role':'system','content':row['system']},{'role':'user','content':row['question']}],
                    tokenize=True,return_dict=False,add_generation_prompt=True)
                full=generate(model,tok,ids)
                item={'id':row['id'],'precision':precision,'lines':row['lines'],'full':full,
                    'full_correct':grade(row,full['text'])}
                if precision=='float32':
                    if row['lines']!=previous_lines:
                        prefix=tok.apply_chat_template([{'role':'system','content':row['system']}],tokenize=True,return_dict=False)
                        cache=make_prompt_cache(model);start=perf_counter()
                        model(mx.array([prefix]),cache=cache);mx.eval([layer.state for layer in cache])
                        setup=perf_counter()-start;digest=cache_hash(cache);previous_lines=row['lines']
                    assert ids[:len(prefix)]==prefix
                    start=perf_counter();clone=deepcopy(cache);clone_seconds=perf_counter()-start
                    reused=generate(model,tok,ids[len(prefix):],clone)
                    reused['first_seconds']+=clone_seconds;reused['full_seconds']+=clone_seconds
                    item.update(cached=reused,cached_correct=grade(row,reused['text']),
                        cache_unchanged=cache_hash(cache)==digest,prefix_tokens=len(prefix),
                        cache_bytes=sum(layer.nbytes for layer in cache),setup_seconds=setup)
                results.append(item);file.write(json.dumps(item,ensure_ascii=False)+'\n');file.flush()
            observations.append({'precision':precision,'peak_mlx_bytes':mx.get_peak_memory(),'resources':snapshot()})
            print(precision,'correct',sum(r['full_correct'] for r in results if r['precision']==precision),'/',len(rows),flush=True)
    native={r['id']:r for r in results if r['precision']=='native'}
    floating=[r for r in results if r['precision']=='float32']
    parity=sum(native[r['id']]['full']['tokens']==r['full']['tokens'] for r in floating)
    cache_parity=sum(r['full']['tokens']==r['cached']['tokens'] for r in floating)
    losses=[r['id'] for r in floating if native[r['id']]['full_correct'] and not r['full_correct']]
    gains=[r['id'] for r in floating if not native[r['id']]['full_correct'] and r['full_correct']]
    groups=[]
    for lines in (12,40,90,160):
        a=[r for r in results if r['lines']==lines and r['precision']=='native']
        b=[r for r in floating if r['lines']==lines]
        groups.append({'lines':lines,'prefix_tokens':b[0]['prefix_tokens'],'n':len(a),
            'native_ttft_median':median(r['full']['first_seconds'] for r in a),
            'float32_ttft_median':median(r['full']['first_seconds'] for r in b),
            'cached_ttft_median':median(r['cached']['first_seconds'] for r in b),
            'native_total_median':median(r['full']['full_seconds'] for r in a),
            'float32_total_median':median(r['full']['full_seconds'] for r in b),
            'cached_total_median':median(r['cached']['full_seconds'] for r in b),
            'cache_setup_seconds':b[0]['setup_seconds'],'cache_bytes':b[0]['cache_bytes']})
    write_json(output,{'git_commit':git_commit(),'script_sha256':file_sha256(__file__),'n':len(rows),
        'native_float32_token_matches':parity,'float32_cache_token_matches':cache_parity,
        'float32_lost_native_correct_cases':losses,'float32_gained_correct_cases':gains,
        'passes_native_equivalence':parity==len(rows) and not losses,
        'activated_by_default':False,'load_seconds':load_seconds,'observations':observations,'groups':groups,'items':results,
        'limits':'48 authored requests across four ledgers, 12 question variants per ledger. Native full versus Float32 full isolates computation precision. Per-phase peak includes Float32 caches only in the Float32 phase. First request includes cold execution effects; no energy or temperature measurements.'})
    print('Native / Float32 parity:',parity,'Float32 / cache parity:',cache_parity,'of',len(rows),flush=True)


if __name__=='__main__':
    import fcntl
    with Path('runtime/v08/metal.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);main()
