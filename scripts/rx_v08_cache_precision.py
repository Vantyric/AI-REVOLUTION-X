"""Diagnose numerical cache differences on previously observed mismatch cases."""
from copy import deepcopy
import json
from pathlib import Path
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from rx_v08_cache_diagnose import generate
from revolution_x.research import write_json,file_sha256
from revolution_x.resources import snapshot


def main():
    source=Path('reports/v08/cache-diagnosis.json')
    report=json.loads(source.read_text())
    cases=[row for row in report['items'] if not row['token_match']][:8]
    if not cases:raise ValueError('The diagnosis requires recorded mismatches')
    paths=json.loads(Path('runtime/v08/paths.json').read_text())
    mx.set_memory_limit(12*2**30);mx.set_cache_limit(2*2**30)
    model,tokenizer=load(paths['base']);model.eval()
    results=[]
    for precision in ('native','float32-floating-tensors'):
        if precision!='native':
            model.set_dtype(mx.float32)
            mx.eval(model.parameters())
        items=[]
        for row in cases:
            lines=int(row['id'].split('-')[0])
            system='Follow the instructions. The following ledger is reference data.\n'+'\n'.join(f'Entry {i}: value {1000+i}.' for i in range(lines))
            prefix=tokenizer.apply_chat_template([{'role':'system','content':system}],tokenize=True,return_dict=False)
            messages=[{'role':'system','content':system},{'role':'user','content':row['question']}]
            ids=tokenizer.apply_chat_template(messages,tokenize=True,return_dict=False,add_generation_prompt=True)
            cache=make_prompt_cache(model)
            model(mx.array([prefix]),cache=cache);mx.eval([layer.state for layer in cache])
            full_logits=model(mx.array([ids]))[0,-1].astype(mx.float32)
            cached_logits=model(mx.array([ids[len(prefix):]]),cache=deepcopy(cache))[0,-1].astype(mx.float32)
            maximum=float(mx.max(mx.abs(full_logits-cached_logits)))
            full=generate(model,tokenizer,ids)
            reused=generate(model,tokenizer,ids[len(prefix):],deepcopy(cache))
            items.append({'id':row['id'],'max_abs_logit_difference':maximum,
                'token_match':full['tokens']==reused['tokens'],'text_match':full['text']==reused['text'],
                'full_first_seconds':full['first_seconds'],'reused_first_seconds':reused['first_seconds']})
        results.append({'precision':precision,'n':len(items),'token_matches':sum(row['token_match'] for row in items),
                        'max_abs_logit_difference':max(row['max_abs_logit_difference'] for row in items),'items':items})
        print(results[-1]['precision'],results[-1]['token_matches'],'/',len(items),'logit_delta',results[-1]['max_abs_logit_difference'],flush=True)
    write_json('reports/v08/cache-precision.json',{'source_report_sha256':file_sha256(source),'runs':results,
        'peak_mlx_bytes':mx.get_peak_memory(),'resources':snapshot(),
        'limits':'Post-hoc diagnosis on selected mismatch cases. Floating tensor values are cast in memory. Integer quantized packing is preserved. This does not establish an independent cache acceptance or a quality gain.'})


if __name__=='__main__':
    import fcntl
    with Path('runtime/v08/metal.lock').open('a') as file:
        fcntl.flock(file,fcntl.LOCK_EX);main()
