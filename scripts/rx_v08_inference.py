"""Equal output-budget code search using visible tests and separate hidden tests."""
import json
import os
from pathlib import Path
from time import perf_counter
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import mlx.core as mx
from mlx_lm import load,stream_generate
from mlx_lm.sample_utils import make_sampler
from revolution_x.research import file_sha256,git_commit,write_json
from rx_v07_code import score


def generate(model,tokenizer,prompt,budget,temperature):
    start=perf_counter();text=[]
    for response in stream_generate(model,tokenizer,prompt,max_tokens=budget,
        sampler=make_sampler(temp=temperature)):
        text.append(response.text)
    return {'text':''.join(text).strip(),'seconds':perf_counter()-start,
            'emitted_tokens':response.generation_tokens,'finish_reason':response.finish_reason}


def main():
    output=Path('reports/v08/inference-code-search.json')
    if output.exists():raise FileExistsError(output)
    mx.set_memory_limit(12*2**30);mx.set_cache_limit(2*2**30)
    model_path=json.loads(Path('runtime/v08/paths.json').read_text())['base']
    model,tokenizer=load(model_path);model.eval()
    data_path=Path('runtime/v07-data/mbpp_qa.json')
    rows=json.loads(data_path.read_text());items=[]
    for index,row in enumerate(rows):
        visible=row['tests'][:1];hidden=row['tests'][1:]
        if not hidden:raise ValueError('Independent hidden assertions required')
        messages=[{'role':'system','content':'Return only a complete Python function.'},
                  {'role':'user','content':row['question']+'\nA visible example test is:\n'+visible[0]}]
        prompt=tokenizer.apply_chat_template(messages,tokenize=True,return_dict=False,
                    add_generation_prompt=True,enable_thinking=False)
        greedy=generate(model,tokenizer,prompt,512,0.0)
        candidates=[]
        for attempt in range(2):
            mx.random.seed(808+2*index+attempt)
            candidate=generate(model,tokenizer,prompt,256,0.4)
            candidate['visible_pass']=score(candidate['text'],row['answer'],visible)
            candidate['hidden_pass']=score(candidate['text'],row['answer'],hidden)
            candidates.append(candidate)
        chosen=next((i for i,candidate in enumerate(candidates) if candidate['visible_pass']),0)
        items.append({'id':row['id'],'greedy':greedy,'greedy_hidden_pass':score(greedy['text'],row['answer'],hidden),
            'candidates':candidates,'chosen':chosen,'selected_hidden_pass':candidates[chosen]['hidden_pass'],
            'first_sample_hidden_pass':candidates[0]['hidden_pass'],
            'oracle_any_hidden_pass':any(candidate['hidden_pass'] for candidate in candidates)})
        print('code-search',len(items),'/',len(rows),flush=True)
    write_json(output,{'git_commit':git_commit(),'dataset_sha256':file_sha256(data_path),'n':len(items),
        'greedy_hidden':sum(row['greedy_hidden_pass'] for row in items),
        'selected_hidden':sum(row['selected_hidden_pass'] for row in items),
        'first_sample_hidden':sum(row['first_sample_hidden_pass'] for row in items),
        'oracle_any_hidden':sum(row['oracle_any_hidden_pass'] for row in items),
        'output_budget_per_case':{'greedy':512,'two_samples':512},'items':items,
        'limitations':'The two-sample arm uses two prefills and executable visible tests. Temperature and selection differ. Hidden assertions are excluded from selection. This measures inference and tool behavior, without weight updates.'})


if __name__=='__main__':
    import fcntl
    with Path('runtime/v08/metal.lock').open('a') as file:
        fcntl.flock(file,fcntl.LOCK_EX);main()
