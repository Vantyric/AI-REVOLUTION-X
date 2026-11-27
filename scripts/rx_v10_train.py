"""Matched Qwen rehearsal ablation with per-update gradient conflict metrics."""
import argparse
from collections import defaultdict
import fcntl
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.tuner.trainer import grad_checkpoint

from revolution_x.research import file_sha256, git_commit, read_jsonl, write_json
from revolution_x.resources import snapshot
from revolution_x.sft import assistant_loss, encode_chat
from rx_v09_train import batch, check_resources, save_checkpoint, tensor_hashes, validation_nll

def protect(target, replay, project):
    """Project only the new-task gradient; hold the reference gradient fixed."""
    target_leaves = dict(tree_flatten(target))
    replay_leaves = dict(tree_flatten(replay))
    dot = mx.array(0.0)
    norm_a = mx.array(0.0)
    norm_b = mx.array(0.0)
    for name, current in target_leaves.items():
        a = current.astype(mx.float32)
        b = replay_leaves[name].astype(mx.float32)
        dot += (a * b).sum()
        norm_a += (a * a).sum()
        norm_b += (b * b).sum()
    cosine = dot / mx.maximum(mx.sqrt(norm_a * norm_b), 1e-20)
    coefficient = mx.minimum(dot, 0) / mx.maximum(norm_b, 1e-20) if project else 0.0
    gradient = tree_map(lambda a, b: ((a.astype(mx.float32) + (1 - coefficient) *
                                     b.astype(mx.float32)) / 2).astype(a.dtype), target, replay)
    return gradient, cosine

def plans(data, seed, updates):
    buckets = [defaultdict(list), defaultdict(list)]
    for item in read_jsonl(data / "train.jsonl"):
        buckets[0 if item["id"].startswith("v10-train-") else 1][item["domain"]].append(item)
    rng = random.Random(seed)
    domain_lists = [sorted(bucket) for bucket in buckets]
    return [
        [rng.choice(bucket[domains[i % len(domains)]]) for bucket, domains in zip(buckets, domain_lists, strict=True)]
        for i in range(updates)
    ]

def train(args):
    initial = snapshot()
    if initial["host_available_bytes"] < 6 * 2**30:
        raise RuntimeError("Need 6 GiB reclaimable memory before loading")
    args.output.mkdir(parents=True, exist_ok=False)
    tick = perf_counter()
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(2 * 2**30)
    mx.reset_peak_memory()
    mx.random.seed(args.seed)
    plan = plans(args.data, args.seed, args.updates)
    config = {"model_revision": args.model.resolve().name, "seed": args.seed,
              "updates": args.updates, "arm": args.arm, "lr": 1e-5,
              "train_sha256": file_sha256(args.data / "train.jsonl"),
              "valid_sha256": file_sha256(args.data / "valid.jsonl"),
              "script_sha256": file_sha256(__file__), "git_commit": git_commit()}
    write_json(args.output / "plan.json", [[item["id"] for item in pair] for pair in plan])
    config["plan_sha256"] = file_sha256(args.output / "plan.json")
    write_json(args.output / "run-config.json", config)
    model, tokenizer = load(str(args.model))
    encoded = [[encode_chat(tokenizer, item["messages"]) for item in pair] for pair in plan]
    valid = [encode_chat(tokenizer, row["messages"]) for row in read_jsonl(args.data / "valid.jsonl")]
    before = validation_nll(model, valid)
    model.freeze()
    lora = {"rank": 8, "scale": 8.0, "dropout": 0.0}
    linear_to_lora_layers(model, 4, lora)
    parameters = {name: mx.array(value) for name, value in tree_flatten(model.trainable_parameters())}
    mx.eval(parameters)
    write_json(args.output / "initial-adapter-sha256.json", tensor_hashes(parameters))
    write_json(args.output / "adapter_config.json", {"fine_tune_type": "lora", "num_layers": 4,
               "lora_parameters": lora, "promoted": False})
    optimizer = optim.AdamW(optim.cosine_decay(1e-5, args.updates, end=2e-6), weight_decay=.01)
    grad_checkpoint(model.layers[0])
    loss_and_grad = nn.value_and_grad(model, assistant_loss)
    tokens = 0
    journal = []
    for step, (new, rehearsal) in enumerate(encoded, 1):
        (new_loss, _), new_gradient = loss_and_grad(model, *batch(new))
        mx.eval(new_loss, new_gradient)
        (replay_loss, _), replay_gradient = loss_and_grad(model, *batch(rehearsal))
        mx.eval(replay_loss, replay_gradient)
        gradient, cosine = protect(new_gradient, replay_gradient, args.arm == "project")
        clipped, norm = optim.clip_grad_norm(gradient, 1.0)
        stats = tuple(float(metric) for metric in (new_loss, replay_loss, cosine, norm))
        if not all(map(math.isfinite, stats)):
            raise RuntimeError(f"Nonfinite training data at step {step}: {stats}")
        optimizer.update(model, clipped)
        mx.eval(model.parameters(), optimizer.state)
        tokens += len(new[0]) + len(rehearsal[0])
        entry = {"step": step, "new_loss": stats[0], "replay_loss": stats[1],
                 "gradient_cosine": stats[2], "gradient_norm": stats[3], "sequence_tokens": tokens,
                 "seconds": perf_counter() - tick, **check_resources(initial)}
        with (args.output / "events.jsonl").open("a") as file:
            file.write(json.dumps(entry) + "\n")
        journal.append(entry)
        if step % 12 == 0 or step == args.updates:
            print(args.arm, step, stats, flush=True)
    weight = save_checkpoint(args.output, args.updates, model, optimizer, config, tokens)
    after = validation_nll(model, valid)
    tensors = dict(tree_flatten(model.trainable_parameters()))
    delta = math.sqrt(sum(float(mx.sum((tensors[k].astype(mx.float32) - v.astype(mx.float32)) ** 2))
                          for k, v in parameters.items()))
    from statistics import median
    report = {"config": config, "trainable_parameters": sum(value.size for value in parameters.values()),
              "checkpoint_sha256": file_sha256(weight), "final_tensor_sha256": tensor_hashes(tensors),
              "adapter_delta_l2": delta, "validation_nll_before": before, "validation_nll_after": after,
              "conflicts": sum(row["gradient_cosine"] < 0 for row in journal),
              "median_gradient_cosine": median(row["gradient_cosine"] for row in journal),
              "sequence_tokens": tokens, "wall_seconds": perf_counter() - tick, "peak_mlx_bytes": mx.get_peak_memory(),
              "peak_process_rss": max(r["rss_bytes"] for r in journal),
              "peak_swap_bytes": max(r["host_swap_used_bytes"] for r in journal),
              "min_reclaimable_bytes": min(r["host_available_bytes"] for r in journal),
              "eligible": False, "promoted": False}
    write_json(args.output / "experiment.json", report)
    print(args.arm, "L2", delta, "conflicts", report["conflicts"], "peak", report["peak_mlx_bytes"], flush=True)

def main():
    parser = argparse.ArgumentParser()
    for field in ("model", "data", "output"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    parser.add_argument("--arm", choices=("mean", "project"), required=True)
    parser.add_argument("--updates", type=int, default=48)
    parser.add_argument("--seed", type=int, default=1010)
    args = parser.parse_args()
    if not 1 <= args.updates <= 96:
        parser.error("Updates must be in [1, 96]")
    with Path("runtime/v08/metal.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        train(args)

if __name__ == "__main__":
    main()
