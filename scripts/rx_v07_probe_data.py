"""Create a small trainability probe with short tokenizer-verified examples."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from revolution_x.sft import encode_chat


def prepare(model, source, output):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model.resolve(strict=True), local_files_only=True, trust_remote_code=False
    )
    selections = {}
    for split, count in (('train', 16), ('valid', 8)):
        path = source / f'{split}.jsonl'
        selected = []
        token_lengths = []
        for line in path.read_text().splitlines():
            messages = json.loads(line)['messages']
            try:
                ids, _ = encode_chat(
                    tokenizer, messages, max_length=112, native_template=True
                )
            except ValueError:
                continue
            selected.append(line)
            token_lengths.append(len(ids))
            if len(selected) == count:
                break
        if len(selected) != count:
            raise ValueError(f'Insufficient short, template-compatible {split} rows')
        selections[split] = ('\n'.join(selected) + '\n', token_lengths)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for split, (rows, lengths) in selections.items():
        (output / f'{split}.jsonl').write_text(rows)
        manifest[split] = {
            'rows': len(lengths), 'max_tokens': max(lengths),
            'sha256': sha256(rows.encode()).hexdigest(),
        }
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('model', 'source', 'output'):
        parser.add_argument(f'--{argument}', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.model, args.source, args.output)
