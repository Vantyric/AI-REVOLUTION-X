#!/usr/bin/env python3
"""Select on development reports and confirm once on an independent split."""
import argparse
import json
from pathlib import Path

from rx_v06_eval import fingerprint, paired

# Fixed before opening either evaluation.
GATE = {
    'intent_gain': 0.05,
    'legacy_python_max_net_loss': 2,
    'retention_max_net_loss': 1,
    'smoke_max_regressions': 0,
    'final_gain': 0.05,
    'final_bootstrap_lower_bound_above': 0.0,
}


def compare(baseline, candidate, suites):
    comparisons = {}
    for suite in suites:
        base_report = json.loads((baseline / f'{suite}.json').read_text())
        tuned_report = json.loads((candidate / f'{suite}.json').read_text())
        if base_report['checkpoint_sha256'] is not None or not tuned_report['checkpoint_sha256']:
            raise ValueError(f'Expected one base and one checkpoint report for {suite}')
        comparisons[suite] = paired(base_report, tuned_report)
    return comparisons


def screen(stats):
    return (
        stats['intent']['delta'] >= GATE['intent_gain']
        and stats['python']['candidate'] >= stats['python']['base'] - GATE['legacy_python_max_net_loss']
        and stats['retention']['candidate'] >= stats['retention']['base'] - GATE['retention_max_net_loss']
        and len(stats['smoke']['losses']) <= GATE['smoke_max_regressions']
    )


def select(args):
    reports = []
    for spec in args.candidate:
        results_path, checkpoint_path = map(Path, spec.split('=', 1))
        checkpoint_sha = fingerprint(checkpoint_path)
        for suite in ('intent', 'python', 'retention', 'smoke'):
            if json.loads((results_path / f'{suite}.json').read_text())['checkpoint_sha256'] != checkpoint_sha:
                raise ValueError(f'Report does not match checkpoint: {suite}')
        stats = compare(args.base, results_path, ('intent', 'python', 'retention', 'smoke'))
        reports.append({'checkpoint': str(checkpoint_path), 'checkpoint_sha256': checkpoint_sha,
                        'paired': stats, 'passes_dev': screen(stats)})
    chosen = max((r for r in reports if r['passes_dev']),
                 key=lambda r: (r['paired']['intent']['delta'], r['paired']['retention']['candidate']),
                 default=None)
    return {'gate': GATE, 'candidates': reports, 'chosen': chosen, 'promoted': False,
            'checkpoint_sha256': chosen and chosen['checkpoint_sha256'],
            'final_sha256': fingerprint(args.final_data)}


def confirm(args):
    choice = json.loads(args.selection.read_text())
    if not choice['chosen'] or choice['gate'] != GATE:
        raise ValueError('No eligible frozen candidate or gate changed')
    report = json.loads((args.tuned / 'final.json').read_text())
    if (report['checkpoint_sha256'] != choice['checkpoint_sha256']
            or report['protocol']['dataset_sha256'] != choice['final_sha256']):
        raise ValueError('Final report differs from frozen selection')
    stats = compare(args.base, args.tuned, ('final',))['final']
    passed = (
        stats['delta'] >= GATE['final_gain']
        and stats['paired_group_bootstrap_95'][0] > GATE['final_bootstrap_lower_bound_above']
    )
    return {'passes_final': passed, 'paired': stats, 'selection_sha256': fingerprint(args.selection),
            'promoted': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    choose = commands.add_parser('select')
    choose.add_argument('--candidate', action='append', required=True, help='report_dir=checkpoint')
    choose.add_argument('--final-data', type=Path, required=True)
    final = commands.add_parser('confirm')
    final.add_argument('--selection', type=Path, required=True)
    final.add_argument('--tuned', type=Path, required=True)
    for command in (choose, final):
        command.add_argument('--base', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    payload = select(args) if args.command == 'select' else confirm(args)
    with args.output.open('x') as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
