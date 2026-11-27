"""Measure context-length bucketing with the exact frozen native batch suite."""
import fcntl
import json
from pathlib import Path
from time import perf_counter

from revolution_x.research import file_sha256, write_json
from revolution_x.resources import snapshot

def main():
    import mlx.core as mx
    from mlx_lm import batch_generate, load
    source = Path("reports/v10/native-batch.json")
    raw = json.loads(source.read_text())
    initial = snapshot()
    if initial["host_available_bytes"] < 6 * 2**30:
        raise RuntimeError("Insufficient reclaimable host memory")
    path = json.loads(Path("runtime/v08/paths.json").read_text())["base"]
    assert Path(path).name == raw["foundation_revision"]
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(2 * 2**30)
    model, tokenizer = load(path)
    model.eval()
    cases = sorted(raw["cases"], key=lambda row: len(row["prompt_tokens"]))
    eos = set(tokenizer.eos_token_ids)
    options = dict(max_tokens=32, completion_batch_size=4, prefill_batch_size=4, return_token_ids=True)
    reference = {}
    for item in raw["results"]["serial"]:
        tokens = item["tokens"]
        reference[item["id"]] = tokens[:-1] if tokens and tokens[-1] in eos else tokens
    mx.reset_peak_memory()
    tick = perf_counter()
    results = []
    for offset in range(0, len(cases), 4):
        block = cases[offset:offset+4]
        output = batch_generate(model, tokenizer, [r["prompt_tokens"] for r in block], **options)
        for row, tokens, text in zip(block, output.token_ids, output.texts, strict=True):
            results.append({"id": row["id"], "tokens_match": tokens == reference[row["id"]],
                            "correct": text.strip() == row["expected"], "tokens": tokens, "text": text})
        status = snapshot()
        if status["host_available_bytes"] < 2 * 2**30 or status["host_swap_used_bytes"] > initial["host_swap_used_bytes"] + 2 * 2**30:
            raise RuntimeError("Resource stop")
    elapsed = perf_counter()-tick
    write_json("reports/v10/native-batch-bucketed.json", {"comparison_sha256": file_sha256(source),
              "n": len(results), "seconds": elapsed, "requests_per_second": len(results)/elapsed,
              "matches": sum(r["tokens_match"] for r in results), "correct": sum(r["correct"] for r in results),
              "peak_mlx_bytes": mx.get_peak_memory(), "host_final": status, "items": results,
              "activation": False, "scope": "Throughput follow-up on already exposed cases. Does not establish prospective equivalence or per-request interactivity."})
    print("Length-bucketed batch", round(elapsed,2), "seconds", sum(r["tokens_match"] for r in results), "matches")

if __name__ == "__main__":
    with Path("runtime/v08/metal.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main()
