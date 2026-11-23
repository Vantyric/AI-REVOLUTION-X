"""Non-gaming candidate promotion gate; a held-out gain does not prove general intelligence."""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def evaluate_pair(base, tuned):
    if base['model_id'] != tuned['model_id'] or base['dataset_sha256'] != tuned['dataset_sha256']:
        raise ValueError('Different models or datasets')
    if len(base['items']) != len(tuned['items']):
        raise ValueError('Different row counts')
    for left, right in zip(base['items'], tuned['items']):
        if any(left.get(k)!=right.get(k) for k in ('id','question','expected')):
            raise ValueError('Question mismatch between reports')
    bm = base.get('metadata',{}); tm=tuned.get('metadata',{})
    for k in ('temperature','max_tokens'):
        if bm.get(k) != tm.get(k):
            raise ValueError(f'Generation setting mismatch: {k}')
    summary = {'n':len(base['items']), 'base_accuracy':base['accuracy'],
               'tuned_accuracy':tuned['accuracy'],
               'delta':tuned['accuracy']-base['accuracy']}
    failures = []
    for a,b in zip(base['items'],tuned['items']):
        if a['correct'] and not b['correct']:
            failures.append({'id':b['id'],'expected':b['expected'], 'raw':b['predicted']})
    summary['regressions'] = failures
    return summary


def score(held_base, held_tuned, smoke_base, smoke_tuned):
    held=evaluate_pair(held_base,held_tuned)
    smoke=evaluate_pair(smoke_base,smoke_tuned)
    # Smoke tests are only sanity checks; >=100 held-out items essential for candidate screening.
    eligible=(held['n']>=100 and held['delta']>=0.03 and
              smoke['tuned_accuracy']>=smoke['base_accuracy'] and
              len(smoke['regressions'])==0)
    return {'heldout':held, 'smoke':smoke,
            'candidate_passes_screen':eligible,
            'note':'Screen only, not a claim of frontier performance. No automatic promotion.'}


def main():
    p=argparse.ArgumentParser()
    for name in ('held_base','held_tuned','smoke_base','smoke_tuned'): p.add_argument(name,type=Path)
    args=p.parse_args()
    objects=[json.loads(getattr(args,n).read_text()) for n in ('held_base','held_tuned','smoke_base','smoke_tuned')]
    print(json.dumps(score(*objects),ensure_ascii=False,indent=2))

if __name__=='__main__': main()
