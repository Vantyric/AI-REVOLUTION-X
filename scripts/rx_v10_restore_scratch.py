"""Verify restored Scratch tensors, optimizer/RNG and a deterministic next update."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from revolution_x.research import file_sha256, write_json
from rx_v10_scratch_boundary import BoundaryCopy, prep

def continuation(state_path, data):
    torch.manual_seed(100)
    model = BoundaryCopy()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.03)
    state = torch.load(state_path, weights_only=True)
    model.load_state_dict(state["weights"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    # Derive a reproducible next stochastic batch from the saved RNG state.
    features, symbols, ops, answers, _ = prep(data)[4]
    selected = torch.randint(len(symbols), (32,))
    loss = F.nll_loss(model(symbols[selected], ops[selected], features).clamp_min(1e-8).log().flatten(0, 1),
                      answers[selected].flatten())
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return model.weights.weight.detach(), float(loss.detach()), selected.tolist()

def main():
    parser = argparse.ArgumentParser()
    for name in ("original", "restored", "data", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    left = file_sha256(args.original)
    right = file_sha256(args.restored)
    if left != right:
        raise ValueError("Restored checkpoint SHA-256 differs")
    dataset = json.loads(args.data.read_text())["train"]
    actual, first_loss, first_ids = continuation(args.original, dataset)
    expected, second_loss, second_ids = continuation(args.restored, dataset)
    if not torch.equal(actual, expected) or first_loss != second_loss or first_ids != second_ids:
        raise ValueError("Restored optimizer/RNG continuation diverged")
    write_json(args.output, {"checkpoint_sha256": left, "dataset_sha256": file_sha256(args.data),
               "exact_next_update": True, "loss": first_loss, "batch": first_ids,
               "scope": "Local CPU replay from a byte-identical copied checkpoint; original frozen weights unchanged."})
    print("Model, optimizer and RNG restored. Next update exact.")

if __name__ == "__main__":
    main()
