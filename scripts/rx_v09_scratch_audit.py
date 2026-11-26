"""Exhaustive held-out audit; the original 200-case prefix is not representative."""
import json
from pathlib import Path
import torch
from revolution_x.architecture_lab import build_shared_decoder
from revolution_x.modern_scratch import build_modern_decoder
from revolution_x.research import file_sha256,paired_comparison,write_json
from rx_v09_scratch import evaluate


def main():
    torch.set_num_threads(2)
    directory=Path('runtime/v09/scratch')
    data=json.loads((directory/'data.json').read_text())
    original=json.loads(Path('reports/v09/scratch.json').read_text())
    runs=[]
    for run in original['runs']:
        label,seed=run['architecture'],run['seed']
        checkpoint=directory/f'{label}-{seed}-1500.pt'
        assert file_sha256(checkpoint)==run['events'][-1]['checkpoint_sha256']
        saved=torch.load(checkpoint,weights_only=True)
        model=build_modern_decoder() if label=='modern-answer' else build_shared_decoder(context=16)
        model.load_state_dict(saved['weights'])
        result=evaluate(model,data['test'])
        entry={'architecture':label,'seed':seed,'dataset_sha256':file_sha256(directory/'data.json'),
            'checkpoint_sha256':file_sha256(checkpoint),**result}
        entry['items']=[dict(item,id=f"{item['a']}-{item['b']}",group=f"{item['a']}-{item['b']}",domain='canonical-addition') for item in result['items']]
        runs.append(entry);print(label,seed,result['correct'],'/',result['n'],flush=True)
    comparisons=[]
    for seed in (909,910):
        base=next(r for r in runs if r['architecture']=='old-full' and r['seed']==seed)
        for label in ('old-answer','modern-answer'):
            candidate=next(r for r in runs if r['architecture']==label and r['seed']==seed)
            comparisons.append({'seed':seed,'candidate':label,**paired_comparison(base,candidate,seed=seed)})
    write_json('reports/v09/scratch-full-test.json',{'runs':runs,'comparisons':comparisons,
        'posthoc_extension':True,'new_training_or_parameter_selection':False,
        'reason':'The originally fixed first 200 pairs overrepresent small first operands. This audits every held-out canonical pair, at the frozen 1500-step checkpoints.'})


if __name__=='__main__':main()
