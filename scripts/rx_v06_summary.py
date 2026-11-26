"""Summarize saved training, screening and confirmation results."""
from pathlib import Path
import json

from rx_v06_select import compare, screen

ROOT = Path('reports/v06')


def evaluate_summary():
    summary = {'base': {}, 'checkpoints': {}, 'training': {}}
    for path in sorted((ROOT / 'base').glob('*.json')):
        report = json.loads(path.read_text())
        summary['base'][path.stem] = {
            'correct': sum(row['correct'] for row in report['items']),
            'n': len(report['items']), 'seconds': report['wall_seconds'],
        }
    for seed in (606, 607):
        experiment = Path(f'runtime/adapters/v06-seed-{seed}/experiment.json')
        if experiment.is_file():
            data = json.loads(experiment.read_text())
            keys = ('weights_actually_changed', 'trainable_parameters', 'adapter_delta_l2',
                    'base_validation_nll', 'final_validation_nll', 'wall_seconds', 'peak_mlx_bytes',
                    'resources', 'checkpoints')
            summary['training'][str(seed)] = {key: data[key] for key in keys}
        for step in ('0000020', '0000040'):
            name = f'{seed}-{step}'
            result = ROOT / name
            suites = ('intent', 'python', 'retention', 'smoke')
            if all((result / f'{suite}.json').is_file() for suite in suites):
                paired = compare(ROOT / 'base', result, suites)
                summary['checkpoints'][name] = {'paired': paired, 'passes_dev': screen(paired)}
    for name in ('selection', 'decision'):
        path = ROOT / f'{name}.json'
        if path.is_file():
            summary[name] = json.loads(path.read_text())
    return summary


if __name__ == '__main__':
    print(json.dumps(evaluate_summary(), ensure_ascii=False, indent=2))
