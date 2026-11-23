"""Merged from the earlier REVOLUTION-X ZIP: reproducible Arabic arithmetic demo.

Converts the prior prompt/completion examples to MLX-LM chat JSONL, and keeps
train/valid/test pairs disjoint. This is not a reasoning benchmark.
"""
from pathlib import Path
import argparse
import hashlib
import json
import random


def examples():
    pairs = [(a, b) for a in range(11, 40) for b in range(5, 20)]
    rng = random.Random(20261123)
    rng.shuffle(pairs)
    return [
        {"messages": [
            {"role": "user", "content": f"أجب برقم فقط: كم يساوي {a} + {b}؟"},
            {"role": "assistant", "content": str(a + b)},
        ]}
        for a, b in pairs[:120]
    ]


def prepare(output: Path):
    # Same split sizes and deterministic seed as the archived v0.1 code.
    records = examples()
    parts = {"train": records[:80], "valid": records[80:100], "test": records[100:120]}
    # Refuse silently replacing a nonmatching dataset; regenerate only with an
    # explicit deletion outside this script, to protect experiment provenance.
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"source": "Merged from ai-revolution-x-v0.1 ZIP Arabic demo generator",
                "seed": 20261123, "license": "locally generated synthetic data",
                "purpose": "pipeline smoke test only", "files": {}}
    for split, rows in parts.items():
        encoded = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows).encode("utf-8")
        file = output / f"{split}.jsonl"
        if file.exists() and file.read_bytes() != encoded:
            raise FileExistsError(f"Refusing to overwrite modified dataset: {file}")
        if not file.exists():
            file.write_bytes(encoded)
        manifest["files"][split] = {"count": len(rows), "sha256": hashlib.sha256(encoded).hexdigest()}
    manifest_file = output / "manifest.json"
    body = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if manifest_file.exists() and manifest_file.read_bytes() != body:
        raise FileExistsError(f"Refusing to overwrite modified manifest: {manifest_file}")
    if not manifest_file.exists():
        manifest_file.write_bytes(body)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("data/lora_arithmetic_ar"))
    args = p.parse_args()
    print(json.dumps(prepare(args.output), ensure_ascii=False, indent=2))
