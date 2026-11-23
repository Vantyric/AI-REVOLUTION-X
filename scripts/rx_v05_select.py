#!/usr/bin/env python3
"""Freeze one development-selected checkpoint, never promote it."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def select(summary_path, eval_dir, output):
    if output.exists():
        raise FileExistsError('Selection is frozen; use a new experiment, not test-set tuning')
    summary=json.loads(summary_path.read_text())
    eligible=[]
    for tag,c in summary['candidates'].items():
        if not c['passes_dev_gate']:
            continue
        report=json.loads((eval_dir/f'{tag}-dev.json').read_text())
        eligible.append((c['metrics']['dev']['net_gain'],c['metrics']['legacy_python']['net_gain'],
                         -report['assistant_validation_nll'],tag,report['metadata']))
    chosen=max(eligible) if eligible else None
    record={'frozen_utc':datetime.now(timezone.utc).isoformat(),'summary_sha256':digest(summary_path),
        'plan_sha256':digest(Path('configs/v05_experiment_plan.json')),
        'selected_tag':chosen[3] if chosen else None,
        'checkpoint':chosen[4]['adapter'] if chosen else None,
        'checkpoint_sha256':chosen[4]['adapter_sha256'] if chosen else None,
        'test_status':'ready_for_one_frozen_comparison' if chosen else 'sealed_no_eligible_candidate',
        'production':'base','promoted':False}
    output.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))
    return record


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--summary',type=Path,required=True)
    p.add_argument('--eval-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();select(a.summary,a.eval_dir,a.output)
