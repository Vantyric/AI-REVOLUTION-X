"""Compare reports only when benchmark hashes and generation settings match."""
from pathlib import Path
import json
import sys

def compare(base: dict, tuned: dict) -> dict:
    for key in ('dataset_sha256', 'model_id', 'n'):
        if base[key] != tuned[key]:
            raise ValueError(f'Incompatible runs: {key} differs')
    for key in ('temperature', 'max_tokens'):
        if base.get('metadata', {}).get(key) != tuned.get('metadata', {}).get(key):
            raise ValueError(f'Incompatible generation settings: {key} differs')
    if base.get('metadata', {}).get('adapter'):
        raise ValueError('Base run unexpectedly used an adapter')
    if not tuned.get('metadata', {}).get('adapter'):
        raise ValueError('Tuned run did not specify an adapter')
    return {'dataset_sha256': base['dataset_sha256'], 'n': base['n'],
            'base_accuracy': base['accuracy'], 'adapter_accuracy': tuned['accuracy'],
            'accuracy_delta': tuned['accuracy'] - base['accuracy'],
            'interpretation': 'Smoke benchmark only: not evidence of frontier model performance.'}

if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('Usage: python scripts/compare_eval.py BASE.json TUNED.json')
    a, b = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
    print(json.dumps(compare(a, b), indent=2))
