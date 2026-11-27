"""Measure native greedy batching against serial execution over varied contexts."""
import argparse
from collections import defaultdict
import fcntl
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from revolution_x.research import file_sha256, git_commit, write_json
from revolution_x.resources import snapshot

def suite(tokenizer):
    contexts = []
    for case in range(32):
        lines = [f"Entry {j:03} has zone {['north','south','east','west'][j % 4]} and value {(17*j + case) % 89}."
                 for j in range((4, 16, 40, 80)[case % 4])]
        key = (case * 7) % len(lines)
        question = (f"Read the ledger and return only the value for Entry {key:03}.\n" + "\n".join(lines))
        if case % 3 == 0:
            question += f"\nاكتب قيمة السطر {key:03} فقط."
        ids = tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=True,
                 return_dict=False, add_generation_prompt=True, enable_thinking=False)
        contexts.append({"id": case, "expected": str((17*key + case) % 89), "prompt_tokens": ids,
                         "context_class": len(lines)})
    return contexts

def run(args):
    import mlx.core as mx
    from mlx_lm import batch_generate, load, stream_generate
    initial = snapshot()
    if initial["host_available_bytes"] < 6 * 2**30:
        raise RuntimeError("Insufficient reclaimable memory")
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(2 * 2**30)
    begin = perf_counter()
    model, tokenizer = load(str(args.model))
    model.eval()
    load_seconds = perf_counter() - begin
    cases = suite(tokenizer)
    records = {}
    allocations = []
    for mode in ("serial", "batch4"):
        mx.reset_peak_memory()
        start = perf_counter()
        items = []
        if mode == "serial":
            for row in cases:
                started = perf_counter()
                first = None
                text, ids = "", []
                for token in stream_generate(model, tokenizer, row["prompt_tokens"], max_tokens=32):
                    if first is None:
                        first = perf_counter()-started
                    ids.append(token.token)
                    text += token.text
                items.append({"id": row["id"], "tokens": ids, "text": text, "ttft_seconds": first,
                              "seconds": perf_counter()-started})
        else:
            for i in range(0, len(cases), 4):
                block = cases[i:i+4]
                started = perf_counter()
                responses = batch_generate(model, tokenizer, [row["prompt_tokens"] for row in block],
                            max_tokens=32, completion_batch_size=4, prefill_batch_size=4, return_token_ids=True)
                duration = perf_counter()-started
                for row, text, ids in zip(block, responses.texts, responses.token_ids, strict=True):
                    items.append({"id": row["id"], "tokens": ids, "text": text, "batch_seconds": duration})
        total = perf_counter()-start
        measured = snapshot()
        if measured["host_available_bytes"] < 2 * 2**30 or measured["host_swap_used_bytes"] > initial["host_swap_used_bytes"] + 2 * 2**30:
            raise RuntimeError("Resource guard triggered")
        for record, case in zip(items, cases, strict=True):
            record["correct"] = record["text"].strip() == case["expected"]
        records[mode] = items
        allocations.append({"mode": mode, "seconds": total, "requests_per_second": len(cases)/total,
                            "generated_tokens_per_second": sum(len(r["tokens"]) for r in items)/total,
                            "peak_mlx_bytes": mx.get_peak_memory(), "resources": measured,
                            "correct": sum(r["correct"] for r in items)})
    groups = defaultdict(list)
    for case, serial, batch in zip(cases, records["serial"], records["batch4"], strict=True):
        match = serial["tokens"] == batch["tokens"]
        groups[case["context_class"]].append({"id": case["id"], "input_tokens": len(case["prompt_tokens"]),
                                             "exact_match": match, "serial_ttft_seconds": serial["ttft_seconds"]})
    totals = {str(group): {"cases": len(rows), "token_matches": sum(r["exact_match"] for r in rows),
                           "median_input_tokens": median(r["input_tokens"] for r in rows),
                           "median_serial_ttft_seconds": median(r["serial_ttft_seconds"] for r in rows)}
              for group, rows in groups.items()}
    matched = sum(r["token_matches"] for r in totals.values())
    write_json(args.output, {"git_commit": git_commit(), "script_sha256": file_sha256(__file__),
        "foundation_revision": args.model.resolve().name, "load_seconds": load_seconds,
        "modes": allocations, "cases": cases, "results": records, "groups": totals,
        "exact_token_matches": matched, "n": len(cases), "passes_native_token_equivalence": matched == len(cases),
        "default_activated": False, "limits": "Single order serial then batched with 32 fresh prompts; includes prefill. Batch API does not expose per-request TTFT. No energy meter."})
    print("Native batches", matched, "/", len(cases), "token-identical", flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with Path("runtime/v08/metal.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args)

if __name__ == "__main__":
    main()
