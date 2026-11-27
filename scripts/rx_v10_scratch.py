"""Scratch control for learning sequence transformations and composing operations."""
import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
import random
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from revolution_x.architecture_lab import build_shared_decoder
from revolution_x.research import file_sha256, git_commit, paired_comparison, write_json

OPERATIONS = "LRSVT"
SYMBOLS = "abcdef"
CONTEXT = 24
STEPS = 1800
BATCH = 32
SEEDS = (1010, 1011)

def transform(text, ops):
    for op in ops:
        if op == "L":
            text = text[1:] + text[:1]
        elif op == "R":
            text = text[-1:] + text[:-1]
        elif op == "S":
            text = text[1] + text[0] + text[2:]
        elif op == "V":
            text = text[::-1]
        elif op == "T":
            text = text[:-2] + text[-1] + text[-2]
        else:
            raise ValueError(f"Unsupported operation: {op}")
    return text

def bucket(text):
    return int.from_bytes(sha256(text.encode()).digest()[:4], "big") % 10

def dataset():
    rng = random.Random(1010)
    combinations = ["".join(seq) for length in range(1, 4) for seq in product(OPERATIONS, repeat=length)]
    train_ops = [ops for ops in combinations if len(ops) == 1 or bucket("ops:" + ops) >= 2]
    novel_ops = [ops for ops in combinations if ops not in train_ops]
    limits = {"train": 4096, "validation": 192, "instances": 384, "new-composition": 384, "new-length": 384}
    rows = {}
    seen = set()
    for split, n in limits.items():
        rows[split] = []
        while len(rows[split]) < n:
            ops = rng.choice(novel_ops if split == "new-composition" else train_ops)
            length = rng.randint(7, 8) if split == "new-length" else rng.randint(4, 6)
            text = "".join(rng.choices(SYMBOLS, k=length))
            hold = bucket("input:" + text)
            if (split == "train" and hold < 2) or (split in {"validation", "instances", "new-composition"} and hold >= 2):
                continue
            prompt = f"{text}|{ops}="
            if prompt in seen:
                continue
            seen.add(prompt)
            rows[split].append({"prompt": prompt, "answer": transform(text, ops), "ops": ops})
    return rows

class Recurrent(nn.Module):
    def __init__(self, width=88):
        super().__init__()
        self.embedding = nn.Embedding(256, width)
        self.gru = nn.GRU(width, width, num_layers=2, batch_first=True)
        self.norm = nn.LayerNorm(width)

    def forward(self, tokens):
        states, _ = self.gru(self.embedding(tokens))
        return F.linear(self.norm(states), self.embedding.weight)

def tensors(rows, answer_only):
    inputs = torch.zeros((len(rows), CONTEXT), dtype=torch.long)
    targets = torch.full_like(inputs, -100)
    for i, row in enumerate(rows):
        sequence = list((row["prompt"] + row["answer"] + "\n").encode())
        inputs[i, :len(sequence)-1] = torch.tensor(sequence[:-1])
        start = len(row["prompt"]) - 1 if answer_only else 0
        targets[i, start:len(sequence)-1] = torch.tensor(sequence[start+1:])
    return inputs, targets

@torch.inference_mode()
def evaluate(model, rows, split):
    by_prompt_length = {}
    for row in rows:
        by_prompt_length.setdefault(len(row["prompt"]), []).append(row)
    output = []
    model.eval()
    for block in by_prompt_length.values():
        for index in range(0, len(block), 32):
            batch = block[index:index+32]
            tokens = torch.tensor([list(row["prompt"].encode()) for row in batch])
            generated = []
            for _ in range(9):
                following = model(tokens)[:, -1].argmax(-1, keepdim=True)
                generated.append(following)
                tokens = torch.cat((tokens, following), dim=1)
            for row, prediction in zip(batch, torch.cat(generated, dim=1).tolist(), strict=True):
                raw = bytes(prediction)
                expected = row["answer"].encode()
                output.append({"id": row["prompt"], "domain": split, "group": row["ops"],
                               "correct": b"\n" in raw and raw.split(b"\n", 1)[0] == expected,
                               "prediction": raw.decode("utf-8", errors="replace"), "answer": row["answer"]})
    model.train()
    return output

def run(args):
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = dataset()
    data_path = args.output / "data.json"
    write_json(data_path, rows)
    dataset_hash = file_sha256(data_path)
    runs = []
    for seed in SEEDS:
        plan = torch.randint(len(rows["train"]), (STEPS, BATCH), generator=torch.Generator().manual_seed(seed))
        for name, answer_only in (("transformer-full", False), ("transformer-answer", True), ("gru-answer", True)):
            torch.manual_seed(seed)
            model = Recurrent() if name.startswith("gru") else build_shared_decoder(context=CONTEXT)
            initial = {key: value.detach().clone() for key, value in model.state_dict().items()}
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
            data, targets = tensors(rows["train"], answer_only)
            tick = perf_counter()
            for indices in plan:
                prediction = model(data[indices])
                loss = F.cross_entropy(prediction.flatten(0, 1), targets[indices].flatten())
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite Scratch loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
            training_seconds = perf_counter()-tick
            state_path = args.output / f"{name}-{seed}.pt"
            torch.save({"weights": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "rng": torch.get_rng_state(), "plan": plan, "step": STEPS,
                        "architecture": name, "seed": seed, "data_sha256": dataset_hash}, state_path)
            results = {}
            for split, cases in rows.items():
                if split != "train":
                    items = evaluate(model, cases, split)
                    results[split] = {"dataset_sha256": dataset_hash,
                                      "n": len(items), "correct": sum(r["correct"] for r in items),
                                      "items": items}
            metrics = {"architecture": name, "seed": seed, "parameters": sum(p.numel() for p in model.parameters()),
                       "steps": STEPS, "padded_input_positions": STEPS * BATCH * CONTEXT,
                       "checkpoint_sha256": file_sha256(state_path), "training_seconds": training_seconds,
                       "weight_delta_l2": sum(float((v - initial[k]).square().sum()) for k,v in model.state_dict().items()) ** .5,
                       "last_train_loss": float(loss.detach()), "results": results}
            write_json(args.output / f"{name}-{seed}.json", metrics)
            runs.append(metrics)
            print(name, seed, {k: (v["correct"],v["n"]) for k,v in results.items()},
                  "seconds", round(training_seconds, 2), flush=True)
    comparisons = []
    for seed in SEEDS:
        full, answer, gru = [r for r in runs if r["seed"] == seed]
        for split in ("instances", "new-composition", "new-length"):
            for before, after in ((full,answer), (answer,gru)):
                statistic = paired_comparison(before["results"][split], after["results"][split], seed=seed)
                comparisons.append({"baseline": before["architecture"], "candidate": after["architecture"],
                                    "split": split, "seed": seed, **statistic})
    write_json(args.output / "decision.json", {"git_commit": git_commit(), "data_sha256": dataset_hash,
               "runs": [{k: v for k,v in r.items() if k != "results"} | {
                        "scores": {s: [v["correct"],v["n"]] for s,v in r["results"].items()}} for r in runs],
               "comparisons": comparisons, "limits": "Finite symbolic transformations. Composition strings can be semantically equivalent. Equal padded positions and samples within seed; FLOPs and supervised tokens differ."})

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runtime/v10/scratch"))
    run(parser.parse_args())

if __name__ == "__main__":
    main()
