"""Fresh length-bucketed batch confirmation with counterbalanced execution order."""
import fcntl
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter

from revolution_x.research import file_sha256, write_json
from revolution_x.resources import snapshot

def run():
    import mlx.core as mx
    from mlx_lm import batch_generate, load, stream_generate
    initial = snapshot()
    if initial["host_available_bytes"] < 6 * 2**30:
        raise RuntimeError("Insufficient reclaimable memory")
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(2 * 2**30)
    path = json.loads(Path("runtime/v08/paths.json").read_text())["base"]
    model, tokenizer = load(path)
    model.eval()
    rng = random.Random(1014)
    def prompt(text):
        return tokenizer.apply_chat_template([{"role": "user", "content": text}],
            tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False)

    data = []
    for length in (7, 13, 29, 53, 67, 91):
        block = []
        for case in range(4):
            keys = rng.sample(range(100, 999), length)
            amounts = [rng.randrange(41, 10_000) for _ in keys]
            selected = rng.randrange(length)
            question = f"اكتب رقم مخزون الرف {keys[selected]} وحده من السجل التالي."
            ledger = "\n".join(f"الرف {key} : مخزون = {amount}" for key, amount in zip(keys, amounts))
            block.append({"id": f"{length}-{case}", "input": prompt(question + "\n" + ledger),
                          "expected": str(amounts[selected])})
        data.append(block)
    dataset_path = Path("runtime/v10/batch-confirm-data.json")
    write_json(dataset_path, data)
    list(stream_generate(model, tokenizer, prompt("Output only 8."), max_tokens=4))
    phases = []
    for index, block in enumerate(data):
        current = {"order": ["serial", "batch4"] if index % 2 == 0 else ["batch4", "serial"]}
        for mode in current["order"]:
            mx.reset_peak_memory()
            start = perf_counter()
            result = []
            if mode == "serial":
                for row in block:
                    request = perf_counter()
                    tokens, text, first = [], "", None
                    for piece in stream_generate(model, tokenizer, row["input"], max_tokens=40):
                        if first is None:
                            first = perf_counter() - request
                        if piece.finish_reason != "stop":
                            tokens.append(piece.token)
                        text += piece.text
                    result.append({"tokens": tokens, "text": text, "ttft_seconds": first})
            else:
                response = batch_generate(model, tokenizer, [row["input"] for row in block], max_tokens=40,
                            prefill_batch_size=4, completion_batch_size=4, return_token_ids=True)
                result = [{"tokens": ids, "text": text}
                          for ids, text in zip(response.token_ids, response.texts, strict=True)]
            current[mode] = {"items": result, "seconds": perf_counter()-start, "peak_mlx_bytes": mx.get_peak_memory()}
        current["matches"] = sum(a["tokens"] == b["tokens"] for a,b in
                                zip(current["serial"]["items"], current["batch4"]["items"], strict=True))
        for mode in current["order"]:
            current[mode]["correct"] = sum(row["expected"] == answer["text"].strip()
                                            for row, answer in zip(block, current[mode]["items"], strict=True))
        phases.append(current)
        resources = snapshot()
        if resources["host_available_bytes"] < 2 * 2**30 or resources["host_swap_used_bytes"] > initial["host_swap_used_bytes"] + 2 * 2**30:
            raise RuntimeError("Resource guard triggered")
        print("Fresh batch block",index+1,"/ 6",current["matches"],flush=True)
    aggregate = {}
    for mode in ("serial", "batch4"):
        total = sum(row[mode]["seconds"] for row in phases)
        aggregate[mode] = {"seconds": total, "requests_per_second": 24/total,
                           "peak_mlx_bytes": max(row[mode]["peak_mlx_bytes"] for row in phases),
                           "correct": sum(row[mode]["correct"] for row in phases)}
    aggregate["serial"]["median_ttft_seconds"] = median(row["ttft_seconds"]
        for phase in phases for row in phase["serial"]["items"])
    matches = sum(row["matches"] for row in phases)
    write_json("reports/v10/native-batch-confirm.json",
        {"data_sha256": file_sha256(dataset_path), "n": 24, "matches": matches, "modes": aggregate,
         "blocks": phases, "resources": resources, "activated": False})
    print("Held-out batch",matches,"/24",aggregate,flush=True)

if __name__ == "__main__":
    with Path("runtime/v08/metal.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run()
