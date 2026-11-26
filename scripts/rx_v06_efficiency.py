"""Paired prefix KV-cache and arithmetic-tool microbenchmark for a local MLX model."""
import argparse
import copy
import json
import statistics
import time
from pathlib import Path
from jinja2 import TemplateError
import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.models.cache import make_prompt_cache
from revolution_x.power import arithmetic_answer
from revolution_x.resources import snapshot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with args.output.open('x') as file:
        start = time.perf_counter()
        model, tok = load(str(args.model.resolve()))
        mx.eval(model.parameters())
        report = dict(load_s=time.perf_counter()-start, model_revision=args.model.name,
                      mlx_device=mx.device_info()['device_name'], initial=snapshot())
        notes = '\n'.join(f'Inventory line {n}: shelf {n%4}.' for n in range(60))
        system = 'Answer with only the numeric result. Archive for reference:\n' + notes
        queries = [('Compute 147 * 83', '12201'), ('احسب ٧٣ × ٦٨', '4964'),
                   ('Compute 407 + 269', '676'), ('Calculate 773 - 328', '445'),
                   ('Compute 198 * 37', '7326'), ('احسب ١٣٩ × ٢٤', '3336')]
        prompts = [tok.apply_chat_template([{'role':'system','content':system},
                   {'role':'user','content':q}],add_generation_prompt=True,tokenize=True,enable_thinking=False)
                   for q,_ in queries]
        try:
            prefix = tok.apply_chat_template([{'role':'system','content':system}],
                                             tokenize=True,add_generation_prompt=False)
        except TemplateError:
            # For user-required templates, use the longest shared prefix on the fixed benchmark.
            prefix = []
            for tokens in zip(*prompts):
                if len(set(tokens)) != 1:
                    break
                prefix.append(tokens[0])
        assert prefix and all(p[:len(prefix)] == prefix and len(p)>len(prefix) for p in prompts)
        shared = make_prompt_cache(model)
        begin=time.perf_counter()
        model(mx.array(prefix)[None,:],cache=shared)
        mx.eval([c.state for c in shared])
        report.update(prefix_tokens=len(prefix),setup_s=time.perf_counter()-begin,
                      kv_bytes=sum(c.nbytes for c in shared))
        rows=[]
        for idx, (prompt,(q,answer)) in enumerate(zip(prompts,queries)):
            row={'prompt':q,'expected':answer,'tokens':len(prompt)}
            for mode in (('full','reuse') if idx%2==0 else ('reuse','full')):
                start=time.perf_counter()
                cache=copy.deepcopy(shared) if mode=='reuse' else None
                remaining=prompt[len(prefix):] if cache else prompt
                first=None
                parts=[]
                for result in stream_generate(model,tok,remaining,max_tokens=16,prompt_cache=cache):
                    if first is None:
                        first=time.perf_counter()-start
                    parts.append(result.text)
                row[mode]=dict(text=''.join(parts).strip(), first_token_s=first,
                               total_s=time.perf_counter()-start,prompt_tps=result.prompt_tps,
                               decode_tps=result.generation_tps,generated=result.generation_tokens)
            start=time.perf_counter()
            row['tool']=arithmetic_answer(q)
            row['tool_s']=time.perf_counter()-start
            rows.append(row)
        report.update(rows=rows,final=snapshot(),peak_mlx_bytes=mx.get_peak_memory(),
                      exact={m:sum(r[m]['text']==r['expected'] for r in rows) for m in ('full','reuse')},
                      identical=sum(r['full']['text']==r['reuse']['text'] for r in rows),
                      tool_correct=sum(r['tool']==r['expected'] for r in rows),
                      median_first_s={m:statistics.median(r[m]['first_token_s'] for r in rows)
                                      for m in ('full','reuse')})
        json.dump(report,file,indent=2,ensure_ascii=False)
        print(report['exact'],report['median_first_s'],report['identical'],report['tool_correct'])
if __name__=='__main__':
    main()
