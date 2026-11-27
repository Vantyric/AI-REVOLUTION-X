"""Test destination-conditioned positional features on unseen longer sequences."""
import argparse
import json
from itertools import product
from pathlib import Path
import random
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from revolution_x.research import file_sha256, git_commit, paired_comparison, write_json
from rx_v10_scratch import OPERATIONS, SYMBOLS, SEEDS, STEPS, BATCH, transform
from rx_v10_scratch_copy import CopyMaps, position_features, evaluate, prep

class BoundaryCopy(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Embedding(len(OPERATIONS) + 1, 20)
        nn.init.zeros_(self.weights.weight)

    def forward(self, symbols, ops, features):
        length = symbols.shape[1]
        transition = features[..., :4]
        regions = features[..., 8:]
        interactions = (transition.unsqueeze(-1) * regions.unsqueeze(-2)).flatten(-2)
        geometry = torch.cat([transition, interactions], dim=-1)
        values = F.one_hot(symbols, len(SYMBOLS)).float()
        identity = torch.eye(length)[None, :, :]
        for operation in ops.T:
            scores = torch.einsum("bf,ijf->bij", self.weights(operation), geometry)
            mapping = torch.where(operation[:, None, None] != 0, scores.softmax(-1), identity)
            values = mapping @ values
        return values

def fresh_cases(old_data):
    rng = random.Random(10471)
    used = {r["prompt"] for rows in old_data.values() for r in rows}
    programs = ["".join(ops) for ops in product(OPERATIONS, repeat=3)]
    result = []
    for length in (7, 8, 9, 10):
        count = 0
        while count < 96:
            text = "".join(rng.choices(SYMBOLS, k=length))
            program = rng.choice(programs)
            prompt = f"{text}|{program}="
            if prompt in used:
                continue
            used.add(prompt)
            result.append({"prompt": prompt, "answer": transform(text, program), "ops": program})
            count += 1
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runtime/v10/scratch-boundary"))
    output = parser.parse_args().output
    torch.set_num_threads(2)
    output.mkdir(exist_ok=False)
    old_data = json.loads(Path("runtime/v10/scratch/data.json").read_text())
    names = ("seed-1010", "seed-1011")
    cases = fresh_cases(old_data)
    write_json(output / "frozen-long-holdout.json", cases)
    digest = file_sha256(output / "frozen-long-holdout.json")
    evaluation = prep(cases)
    rows = old_data["train"]
    training = prep(rows)
    lookup = {row["prompt"]: (length, i) for length, values in training.items() for i, row in enumerate(values[-1])}
    runs = {}
    for seed, name in zip(SEEDS, names, strict=True):
        torch.manual_seed(seed)
        model = BoundaryCopy()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.03)
        plan = torch.randint(len(rows), (STEPS, BATCH), generator=torch.Generator().manual_seed(seed))
        tick = perf_counter()
        for batch in plan:
            selected = {}
            for index in batch:
                length, offset = lookup[rows[index]["prompt"]]
                selected.setdefault(length, []).append(offset)
            optimizer.zero_grad(set_to_none=True)
            for length, indices in selected.items():
                features, symbols, ops, answers, _ = training[length]
                predicted = model(symbols[indices], ops[indices], features)
                loss = F.nll_loss(predicted.clamp_min(1e-8).log().flatten(0, 1), answers[indices].flatten())
                (loss * len(indices) / BATCH).backward()
            optimizer.step()
        elapsed = perf_counter()-tick
        old = CopyMaps()
        old.load_state_dict(torch.load(f"runtime/v10/scratch-copy/copy-{seed}.pt", weights_only=True)["weights"])
        baseline = evaluate(old, evaluation, "new-length", digest)
        candidate = evaluate(model, evaluation, "new-length", digest)
        paired = paired_comparison(baseline, candidate, seed=seed)
        path = output / f"boundary-{seed}.pt"
        torch.save({"weights": model.state_dict(), "optimizer": optimizer.state_dict(), "seed": seed,
                    "rng": torch.get_rng_state(), "plan": plan}, path)
        runs[name] = {"parameters": model.weights.weight.numel(), "training_seconds": elapsed,
                      "checkpoint_sha256": file_sha256(path), "weight_delta_l2": float(model.weights.weight.detach().norm()),
                      "baseline": baseline, "candidate": candidate, "paired": paired}
        print(name, "baseline", baseline["correct"], "candidate", candidate["correct"], "/", candidate["n"], flush=True)
    write_json(output / "decision.json", {"git_commit": git_commit(), "rows_sha256": digest, "runs": runs,
        "scope": "Same training answers and seed sample plans. Strong task prior knows length, operation tokens and generic transition relations, but learns the mapping from data. New 7–10 token inputs only. No general-language claim."})

if __name__ == "__main__":
    main()
