"""Create small demo-format chat data from a deterministic synthetic addition task.

Training data is not an endorsement that LoRA materially improves intelligence.
"""
from pathlib import Path
import json
import random
import hashlib
import argparse


def prepare(output: Path, count: int = 200, seed: int = 2026) -> dict:
    if not 40 <= count <= 2500:
        raise ValueError("Use 40..2500 unique pairs")
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    chosen = rng.sample([(a, b) for a in range(100) for b in range(100)], count)
    train_n = int(count * .8)
    valid_n = int(count * .1)
    groups = {
        "train": chosen[:train_n],
        "valid": chosen[train_n:train_n + valid_n],
        "test": chosen[train_n + valid_n:]
    }
    manifest = {"seed": seed, "data_origin": "Locally generated additions with non-overlapping operand pairs", "files": {}}
    for name, pairs in groups.items():
        examples = [{"messages": [
            {"role": "user", "content": f"Calculate {a} + {b}. Reply with only the integer."},
            {"role": "assistant", "content": str(a + b)}
        ]} for a, b in pairs]
        raw = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in examples)
        (output / f"{name}.jsonl").write_text(raw, encoding="utf-8")
        manifest["files"][name] = {"count": len(pairs), "sha256": hashlib.sha256(raw.encode()).hexdigest()}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/lora_demo"))
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    print(json.dumps(prepare(args.output, args.count, args.seed), indent=2))
