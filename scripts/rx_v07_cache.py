"""Paired one-process Metal measurements across distinct requests and prefix sizes."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from revolution_x.resources import snapshot
from revolution_x.power import arithmetic_answer

QUESTIONS = (
    'Compute {a} + {b}',
    'احسب {a} × {b}',
    'Read the archive. Which shelf is recorded on line {a}? Use the number only.',
    'شنو يطبع الكود؟ اكتب الرقم فقط. print(sum([{a}, {b}, 3]))',
    'Does {a} exceed {b}? Answer yes or no only.',
    'أكتب العدد الأكبر من {a} و{b} بس، بالأرقام.',
    'Output a JSON object with keys a and b for {a} and {b}.',
    'ترجم كلمة archive للغة العربية بكلمة وحدة.',
    'What will Python print? print(({a} // {b}) + 2)',
    'اكتب رقم الرف للسطر {a} من دليل المخزن فقط.',
)


def measure(model, tok, prompt, cache=None, bits=None):
    import mlx.core as mx
    from mlx_lm import stream_generate
    mx.reset_peak_memory()
    tick = perf_counter()
    first = None
    chunks = []
    for response in stream_generate(model,tok,prompt,max_tokens=12,prompt_cache=cache,
                                     kv_bits=bits,quantized_kv_start=0):
        if first is None:
            first = perf_counter()-tick
        chunks.append(response.text)
    return {'text':''.join(chunks).strip(),'first_s':first,'total_s':perf_counter()-tick,
            'decode_tps':response.generation_tps,'prefill_tps':response.prompt_tps,
            'peak_bytes':mx.get_peak_memory()}


def benchmark(model_path, output, cases_per_context):
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache
    mx.set_memory_limit(12*2**30)
    mx.set_cache_limit(2*2**30)
    model,tok=load(str(model_path))
    initial=snapshot()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    progress = output.with_suffix('.progress.jsonl')
    groups=[]
    for lines in (12,27,55,105):
        content='Use the reference archive when relevant.\n'+'\n'.join(
            f'Line {i}: shelf {i%9}.' for i in range(lines))
        messages=[{'role':'system','content':content}]
        prefix=tok.apply_chat_template(messages,tokenize=True,return_dict=False)
        cache=make_prompt_cache(model)
        tick=perf_counter()
        model(mx.array(prefix)[None,:],cache=cache)
        mx.eval([layer.state for layer in cache])
        setup=perf_counter()-tick
        rows=[]
        for i in range(cases_per_context):
            a=(i*7+lines)%min(lines,41)+1
            b=(i*3+lines)%19+2
            prompt=QUESTIONS[i%len(QUESTIONS)].format(a=a,b=b)
            if i%len(QUESTIONS)==7:
                word=('archive','index','reference','inventory','directory')[i//10%5]
                prompt=f'ترجم كلمة {word} للغة العربية بكلمة وحدة.'
            ids=tok.apply_chat_template(messages+[{'role':'user','content':prompt}],
                tokenize=True,return_dict=False,add_generation_prompt=True)
            if not ids[:len(prefix)]==prefix or len(ids)<=len(prefix):
                raise ValueError('Prefix token mismatch')
            row={'prompt':prompt}
            methods = ('full','cached') if i%2==0 else ('cached','full')
            for method in methods:
                if method=='cached':
                    # Include the cost of cloning the cache in the application timing.
                    clone_start=perf_counter()
                    cache_copy=deepcopy(cache)
                    clone_s=perf_counter()-clone_start
                    row[method]=measure(model,tok,ids[len(prefix):],cache_copy)
                    row[method]['first_s']+=clone_s
                    row[method]['total_s']+=clone_s
                    del cache_copy
                else:
                    row[method]=measure(model,tok,ids)
            if i<8:
                row['kv4']=measure(model,tok,ids,bits=4)
            if i%len(QUESTIONS) in (0,1):
                expected=str(a+b if i%len(QUESTIONS)==0 else a*b)
                tool_start=perf_counter()
                tool=arithmetic_answer(prompt)
                row['arithmetic']={'expected':expected,'tool':tool,'seconds':perf_counter()-tool_start,
                                    'model_exact':row['full']['text']==expected,'tool_exact':tool==expected}
            rows.append(row)
        stats={}
        for method in ('full','cached','kv4'):
            chosen=[r[method] for r in rows if method in r]
            stats[method]={field:median(r[field] for r in chosen) for field in ('first_s','total_s','decode_tps','peak_bytes')}
            stats[method]['n']=len(chosen)
        group={'prefix_tokens':len(prefix),'cache_bytes':sum(layer.nbytes for layer in cache),
               'setup_s':setup,'identical':sum(r['full']['text']==r['cached']['text'] for r in rows),
               'kv4_identical':sum(r['full']['text']==r['kv4']['text'] for r in rows if 'kv4' in r),
               'metrics':stats,'rows':rows}
        groups.append(group)
        with progress.open('a') as checkpoint:
            checkpoint.write(json.dumps(group,ensure_ascii=False)+'\n')
        print(group['prefix_tokens'],group['identical'],stats,flush=True)
    with output.open('x') as file:
        json.dump({'model_revision':model_path.resolve().name,'initial':initial,'final':snapshot(),
                   'cases':sum(len(g['rows']) for g in groups),'groups':groups},file,ensure_ascii=False,indent=2)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--cases-per-context',type=int,choices=range(1,51),default=50)
    args=p.parse_args()
    benchmark(args.model,args.output,args.cases_per_context)
