#!/usr/bin/env python3
"""Decide one untouched final comparison, with no automatic deployment."""
import argparse
import hashlib
import json
from pathlib import Path
from rx_v05_score import paired


def confirm(selection, final_dir, output):
    if output.exists():
        raise FileExistsError(output)
    frozen=json.loads(selection.read_text())
    plan_path=Path('configs/v05_experiment_plan.json')
    if hashlib.sha256(plan_path.read_bytes()).hexdigest()!=frozen['plan_sha256']:
        raise ValueError('Acceptance plan changed after selection')
    plan=json.loads(plan_path.read_text())['final_confirmation']
    result={'production':'base','promoted':False,'selection':frozen}
    if not frozen['checkpoint']:
        result.update(final_test='sealed_no_eligible_candidate',candidate_status='all_rejected_on_development')
    else:
        base=json.loads((final_dir/'base-final.json').read_text())
        candidate=json.loads((final_dir/(frozen['selected_tag']+'-final.json')).read_text())
        if candidate['metadata']['adapter_sha256']!=frozen['checkpoint_sha256']:
            raise ValueError('Final comparison uses a different checkpoint')
        metrics=paired(base,candidate)
        passes=(metrics['paired_accuracy_delta']>=plan['min_accuracy_gain']-1e-12 and
                metrics['one_sided_exact_p_unadjusted']<=plan['one_sided_exact_p_max'] and
                not metrics['invalid_ids'])
        result.update(final_test='evaluated_one_frozen_candidate',final_metrics=metrics,
            candidate_status='passed_narrow_final_test' if passes else 'rejected_on_final_test',
            claim=('Narrow synthetic task improvement only; one seed; requires broader independent confirmation'
                   if passes else 'No accepted improvement; retain base'))
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--selection',type=Path,required=True)
    p.add_argument('--final-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();confirm(a.selection,a.final_dir,a.output)
