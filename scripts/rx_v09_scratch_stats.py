"""Paired finite-task uncertainty at frozen Scratch checkpoints; no reselection."""
import json
from pathlib import Path
from revolution_x.research import paired_comparison,write_json
source=json.loads(Path('reports/v09/scratch-scale.json').read_text())
def wrapped(run):
    return {'dataset_sha256':source['confirmation_sha256'],'items':[{'id':f"{r['a']}-{r['b']}",
        'domain':'two-digit-addition','group':f"{r['a']}-{r['b']}",'correct':r['correct']} for r in run['confirmation']['items']]}
comparisons=[]
for seed in (909,910):
    small=next(r for r in source['runs'] if r['width']==64 and r['seed']==seed)
    large=next(r for r in source['runs'] if r['width']==192 and r['seed']==seed)
    comparisons.append({'seed':seed,'candidate':'width64','base':'width192',**paired_comparison(wrapped(large),wrapped(small),seed=seed)})
write_json('reports/v09/scratch-scale-paired.json',{'comparisons':comparisons,
    'limits':'Paired bootstrap over 391 unseen canonical addition pairs at frozen checkpoints. Two seeds only; not a confidence interval over random optimizer seeds or general intelligence.'})
print([(r['seed'],r['gain'],r['grouped_ci95']) for r in comparisons])
