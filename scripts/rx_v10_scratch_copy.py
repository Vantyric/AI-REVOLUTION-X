"""Learn reusable soft position maps from observed input/output strings."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from collections import defaultdict

import torch
from torch import nn
from torch.nn import functional as F

from revolution_x.research import file_sha256, git_commit, paired_comparison, write_json
from rx_v10_scratch import OPERATIONS, SYMBOLS, SEEDS, STEPS, BATCH

def position_features(length):
    axis = torch.arange(length)
    source = axis[None, :].expand(length, length)
    destination = axis[:, None].expand(length, length)
    delta = source - destination
    # These operation-independent features are available at all input lengths.
    return torch.stack([delta == 0, delta % length == 1, delta % length == length - 1,
                        source + destination == length - 1, source == 0, source == 1,
                        source == length - 2, source == length - 1, destination == 0,
                        destination == 1, destination == length - 2, destination == length - 1], -1).float()

def encode_length(rows):
    texts, ops, answers = [], [], []
    for row in rows:
        text, program = row["prompt"][:-1].split("|")
        texts.append([SYMBOLS.index(symbol) for symbol in text])
        ops.append([OPERATIONS.index(op) + 1 for op in program] + [0] * (3 - len(program)))
        answers.append([SYMBOLS.index(symbol) for symbol in row["answer"]])
    return torch.tensor(texts), torch.tensor(ops), torch.tensor(answers)

class CopyMaps(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Embedding(len(OPERATIONS) + 1, 24)
        nn.init.zeros_(self.weights.weight)

    def forward(self, symbols, ops, features):
        values = F.one_hot(symbols, len(SYMBOLS)).float()
        length = symbols.shape[1]
        identity = torch.eye(length)[None, :, :]
        for i in range(ops.shape[1]):
            coefficients, pair = self.weights(ops[:, i]).chunk(2, dim=-1)
            output_selection = features[:, :1, 8:]
            input_selection = features[:1, :, 4:8]
            regional = torch.cat([output_selection.expand_as(features[..., 8:]), input_selection.expand_as(features[..., 4:8])], -1)
            gated = torch.cat([regional[..., :4] * features[..., :4],
                               (regional[..., :4] * features[..., :4]).square(),
                               regional[..., 4:]], -1)
            scores = torch.einsum("bf,ijf->bij", coefficients, features)
            scores = scores + torch.einsum("bf,ijf->bij", pair, gated)
            selection = torch.where(ops[:, i, None, None] != 0,
                                    torch.softmax(scores, dim=-1), identity)
            values = selection @ values
        return values

def group_by_length(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[len(row["answer"])].append(row)
    return groups

def prep(rows):
    return {length: (position_features(length), *encode_length(group), group)
            for length, group in group_by_length(rows).items()}

@torch.inference_mode()
def evaluate(model, prepared, split, digest):
    items = []
    for features, symbols, ops, answers, rows in prepared.values():
        predictions = model(symbols, ops, features).argmax(-1)
        for row, prediction, answer in zip(rows, predictions, answers, strict=True):
            items.append({"id": row["prompt"], "group": row["ops"], "domain": split,
                          "prediction": "".join(SYMBOLS[token] for token in prediction),
                          "answer": row["answer"], "correct": bool(torch.equal(prediction, answer))})
    return {"dataset_sha256": digest, "items": items, "correct": sum(row["correct"] for row in items), "n": len(items)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=Path("runtime/v10/scratch"))
    parser.add_argument("--output", type=Path, default=Path("runtime/v10/scratch-copy"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    data_path = args.reference / "data.json"
    digest = file_sha256(data_path)
    data = json.loads(data_path.read_text())
    # Allocate training rows to length-homogeneous batches, preserving the exact sampled IDs.
    rows = data.pop("train")
    splits = {name: prep(items) for name, items in data.items()}
    training = prep(rows)
    lookup = {row["prompt"]: [length, i] for length, values in training.items() for i, row in enumerate(values[-1])}
    runs = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = CopyMaps()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.03)
        baseline = json.loads((args.reference / f"transformer-answer-{seed}.json").read_text())
        before = {name: evaluate(model, prepared, name, digest) for name, prepared in splits.items()}
        plan = torch.randint(len(rows), (STEPS, BATCH), generator=torch.Generator().manual_seed(seed))
        tick = perf_counter()
        for ids in plan:
            groups = defaultdict(list)
            for index in ids:
                length, row = lookup[rows[index]["prompt"]]
                groups[length].append(row)
            optimizer.zero_grad(set_to_none=True)
            for length, selected in groups.items():
                features, symbols, ops, answers, _ = training[length]
                probability = model(symbols[selected], ops[selected], features)
                loss = F.nll_loss(probability.clamp_min(1e-8).log().flatten(0, 1),
                                  answers[selected].flatten(), reduction="mean")
                (loss * len(selected) / BATCH).backward()
            optimizer.step()
        elapsed = perf_counter() - tick
        output = args.output / f"copy-{seed}.pt"
        torch.save({"weights": model.state_dict(), "optimizer": optimizer.state_dict(), "plan": plan,
                    "rng": torch.get_rng_state(), "seed": seed, "data_sha256": digest}, output)
        results = {}
        for split, prepared in splits.items():
            after = evaluate(model, prepared, split, digest)
            score = paired_comparison(baseline["results"][split], after, seed=seed)
            results[split] = {"untuned": before[split]["correct"], "correct": after["correct"], "n": after["n"],
                              "comparison": score, "items": after["items"]}
        run = {"seed": seed, "steps": STEPS, "training_seconds": elapsed, "parameters": model.weights.weight.numel(),
               "weight_delta_l2": float(model.weights.weight.detach().norm()),
               "checkpoint_sha256": file_sha256(output), "results": results}
        write_json(args.output / f"copy-{seed}.json", run)
        runs.append({k:v for k,v in run.items() if k != "results"} | {
            "scores": {k:[v["correct"],v["n"]] for k,v in results.items()}})
        print(seed, runs[-1]["scores"], "seconds", round(elapsed,2), flush=True)
    write_json(args.output / "decision.json", {"git_commit": git_commit(), "data_sha256": digest, "runs": runs,
        "limitations": "Task-specific copy and positional priors, including wrap and mirror. Identical sampled examples per seed but explicit length and operation interface, not an equal architecture or FLOP comparison. Known task sets are exposed to architectural design."})

if __name__ == "__main__":
    main()
