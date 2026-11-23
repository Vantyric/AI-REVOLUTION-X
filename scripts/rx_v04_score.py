#!/usr/bin/env python3
"""Compare v0.4 candidate with the SAME base under locked validation settings."""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path


def analyze(base:dict,tuned:dict)->dict:
    for key in ('model_id','dataset_sha256','n'):
        if base[key]!=tuned[key]:raise ValueError(f'Mismatch: {key}')
    if base['metadata'].get('adapter') is not None:raise ValueError('Baseline must use no adapter')
    if not tuned['metadata'].get('adapter'):raise ValueError('Candidate lacks adapter')
    for key in ('temperature','max_tokens'):
        if base['metadata'].get(key)!=tuned['metadata'].get(key):raise ValueError(f'Mismatch: {key}')
    a=base['items'];b=tuned['items']
    if len(a)!=len(b) or len(a)!=base['n']:raise ValueError('Invalid item count')
    if [(x['id'],x['question'],x['expected']) for x in a] != [(x['id'],x['question'],x['expected']) for x in b]:
        raise ValueError('Different evaluation questions')
    regressed=[x['id'] for x,y in zip(a,b) if x['correct'] and not y['correct']]
    improved=[x['id'] for x,y in zip(a,b) if not x['correct'] and y['correct']]
    invalid=[x['id'] for x in b if not x['predicted'].strip() or '<tool_call' in x['predicted'] or '</tool_call>' in x['predicted']]
    return {'n':len(a),'baseline_correct':sum(bool(x['correct']) for x in a),
            'candidate_correct':sum(bool(x['correct']) for x in b),
            'baseline_accuracy':base['accuracy'],'candidate_accuracy':tuned['accuracy'],
            'improvements':improved,'regressions':regressed,'invalid_output_ids':invalid,
            'exactly_unchanged':sum(x['predicted']==y['predicted'] for x,y in zip(a,b))}


def score(pairs:dict[str,tuple[Path,Path]],output:Path)->dict:
    stats={}
    for name,(base,tuned) in pairs.items():
        stats[name]=analyze(json.loads(base.read_text()),json.loads(tuned.read_text()))
    code=stats['python_valid'];ret=stats['retention'];smoke=stats['smoke']
    passed=(code['candidate_accuracy']>=code['baseline_accuracy']+0.02
            and len(code['improvements'])>len(code['regressions'])
            and len(ret['regressions'])<=1
            and ret['candidate_accuracy']>=ret['baseline_accuracy']-1/ret['n']-1e-9
            and not smoke['regressions']
            and not any(s['invalid_output_ids'] for s in stats.values()))
    out={'version':'v0.4-executed-python-pilot-1','validation_candidate_passes':passed,
         'promoted':False,'metrics':stats,
         'warning':'Synthetic checks only. NO claim of model-wide improvement; final test remains untouched.'}
    if output.exists():raise FileExistsError(f'Refuse overwrite: {output}')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('SUMMARY:',output)
    print('Python validation:',code['baseline_correct'],'->',code['candidate_correct'],'/',code['n'])
    print('Retention:',ret['baseline_correct'],'->',ret['candidate_correct'],'/',ret['n'])
    print('Smoke:',smoke['baseline_correct'],'->',smoke['candidate_correct'],'/',smoke['n'])
    print('SCREEN PASSED:',passed, '(never auto-promoted)')
    return out


def main():
    p=argparse.ArgumentParser()
    for label in ('python_valid','retention','smoke'):
        p.add_argument(f'--{label.replace("_","-")}-base',type=Path,required=True)
        p.add_argument(f'--{label.replace("_","-")}-tuned',type=Path,required=True)
    p.add_argument('--output',required=True,type=Path)
    a=vars(p.parse_args())
    pairs={s:(a[f'{s}_base'],a[f'{s}_tuned']) for s in ('python_valid','retention','smoke')}
    score(pairs,a['output'])

if __name__=='__main__':main()
