"""Fast, self-contained validation of chat JSONL and split leakage."""
from pathlib import Path
import argparse
import json
import hashlib


def validate(directory: Path) -> dict:
    result = {}
    seen = set()
    for split in ('train', 'valid', 'test'):
        file = directory / f'{split}.jsonl'
        data = file.read_bytes()
        lines = [x for x in data.splitlines() if x.strip()]
        if not lines:
            raise ValueError(f'{split} is empty')
        for idx, line in enumerate(lines, start=1):
            item = json.loads(line)
            messages = item.get('messages')
            if not (isinstance(messages, list) and len(messages) >= 2
                    and messages[-1]['role'] == 'assistant'
                    and any(m.get('role') == 'user' for m in messages)):
                raise ValueError(f'{split}:{idx} invalid chat data')
            for m in messages:
                if not (m.get('role') in ('system', 'user', 'assistant') and isinstance(m.get('content'), str)):
                    raise ValueError(f'{split}:{idx} invalid message')
            signature = tuple((m['role'], m['content']) for m in messages if m['role'] == 'user')
            if signature in seen:
                raise ValueError(f'Repeated user prompt across train/validation/test: {split}:{idx}')
            seen.add(signature)
        result[split] = {'count': len(lines), 'sha256': hashlib.sha256(data).hexdigest()}
    manifest = directory / 'manifest.json'
    if manifest.exists():
        metadata = json.loads(manifest.read_text(encoding='utf-8'))
        if 'files' in metadata:
            reference = metadata['files']
            lookup = lambda split: split  # v0.1-v0.3 manifest format
        elif 'dataset' in metadata:
            reference = metadata['dataset']
            lookup = lambda split: f'{split}.jsonl'  # v0.4 manifest format
        else:
            raise ValueError('Unsupported manifest format: missing files/dataset')
        if not isinstance(reference, dict):
            raise ValueError('Invalid manifest: files/dataset must be an object')
        for split in result:
            expected = reference.get(lookup(split))
            if result[split] != expected:
                raise ValueError(f'Data hash/count mismatch in {split}')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', type=Path, default=Path('data/lora_demo'))
    args = parser.parse_args()
    print(json.dumps(validate(args.dir), indent=2))
