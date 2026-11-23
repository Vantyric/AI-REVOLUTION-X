#!/usr/bin/env python3
"""Strict paired comparisons and a frozen development screening gate."""
import argparse
import json
import math
from pathlib import Path
from revolution_x.eval import parse_integer_answer


GATE = {'dev_min_net_gain':3, 'legacy_python_min_net_gain':0,
        'retention_max_regressed_cases':1, 'smoke_max_regressed_cases':0,
        'no_invalid_outputs':True, 'promoted':False}


def paired(base, candidate):
    for k in ('model_id','dataset_sha256','prompt_tokens_sha256','n'):
        if base[k] != candidate[k]:
            raise ValueError('Incompatible '+k)
    if base['metadata']['adapter'] is not None or not candidate['metadata']['adapter']:
        raise ValueError('Require base and candidate')
    for k in ('temperature','max_tokens','seed','legacy_suffix','chat_template_sha256'):
        if base['metadata'][k] != candidate['metadata'][k]:
            raise ValueError('Incompatible '+k)
    a,b = base['items'],candidate['items']
    if len(a)!=base['n'] or len(b)!=base['n'] or not a:
        raise ValueError('Invalid counts')
    if [(x['id'],x['question'],x['expected']) for x in a] != [(x['id'],x['question'],x['expected']) for x in b]:
        raise ValueError('Different cases')
    wins = [x['id'] for x,y in zip(a,b) if not x['correct'] and y['correct']]
    losses = [x['id'] for x,y in zip(a,b) if x['correct'] and not y['correct']]
    n = len(wins)+len(losses)
    p = sum(math.comb(n,k) for k in range(len(wins),n+1))/2**n if n else 1.0
    numeric = [(x,y) for x,y in zip(a,b) if parse_integer_answer(x['expected']) is not None]
    shared = [(x,y) for x,y in numeric if parse_integer_answer(x['predicted']) is not None
              and parse_integer_answer(y['predicted']) is not None]
    return {'n':len(a), 'baseline_correct':sum(x['correct'] for x in a),
        'candidate_correct':sum(x['correct'] for x in b),
        'net_gain':len(wins)-len(losses),'improvements':wins,'regressions':losses,
        'invalid_ids':[x['id'] for x in b if x['invalid']],
        'unchanged_outputs':sum(x['predicted']==y['predicted'] for x,y in zip(a,b)),
        'one_sided_exact_p_unadjusted':p,
        'numeric_format':{'n':len(numeric),
            'baseline_valid_integer_outputs':sum(parse_integer_answer(x['predicted']) is not None for x,y in numeric),
            'candidate_valid_integer_outputs':sum(parse_integer_answer(y['predicted']) is not None for x,y in numeric),
            'both_valid_n':len(shared), 'both_valid_baseline_correct':sum(x['correct'] for x,y in shared),
            'both_valid_candidate_correct':sum(y['correct'] for x,y in shared)},
        'paired_accuracy_delta':(len(wins)-len(losses))/len(a)}


def summarize(directory, output):
    if output.exists():
        raise FileExistsError(output)
    candidates = {}
    for path in sorted(directory.glob('*-dev.json')):
        if path.name.startswith('base-'):
            continue
        tag = path.name.removesuffix('-dev.json')
        stats = {s:paired(json.loads((directory/f'base-{s}.json').read_text()),
                          json.loads((directory/f'{tag}-{s}.json').read_text()))
                 for s in ('dev','legacy_python','retention','smoke')}
        passed = (stats['dev']['net_gain'] >= GATE['dev_min_net_gain'] and
                  stats['legacy_python']['net_gain'] >= GATE['legacy_python_min_net_gain'] and
                  len(stats['retention']['regressions']) <= GATE['retention_max_regressed_cases'] and
                  not stats['smoke']['regressions'] and
                  not any(x['invalid_ids'] for x in stats.values()))
        candidates[tag] = {'metrics':stats,'passes_dev_gate':passed, 'promoted':False}
    result = {'gate':GATE,'candidates':candidates,
        'final_test_status':'SEALED; evaluate only one frozen development-selected candidate',
        'limitations':'Development screening with multiple checkpoints, not confirmatory evidence. Exact p values are unadjusted and cannot establish model-wide improvement.'}
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();summarize(a.directory,a.output)
