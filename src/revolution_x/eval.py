"""Transparent held-out testing for JSON QA and MLX-LM chat JSONL datasets.

Exact-answer arithmetic checks are demonstrations, not frontier comparisons.
"""
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter
from datetime import datetime, timezone


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold().strip().rstrip(".。!؟"))


def parse_integer_answer(value: str) -> int | None:
    """Ported from the previously generated ZIP; reject multi-answer responses."""
    value = value.strip()
    if re.fullmatch(r"[-+]?\d+", value):
        return int(value)
    match = re.fullmatch(r"(?:الجواب\s*[:：]\s*|Answer\s*[:：]\s*)?([-+]?\d+)[.。]?", value, re.I)
    return int(match.group(1)) if match else None


def _load_cases(data_bytes: bytes, suffix: str) -> list[dict]:
    if suffix == ".jsonl":
        items = [json.loads(line) for line in data_bytes.splitlines() if line.strip()]
        cases = []
        for index, item in enumerate(items):
            messages = item.get("messages")
            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError(f"Malformed chat item {index}")
            if messages[-1].get("role") != "assistant":
                raise ValueError(f"Chat item {index} must end with an assistant reference")
            users = [m["content"] for m in messages[:-1] if m.get("role") == "user"]
            if not users:
                raise ValueError(f"Chat item {index} is missing a user message")
            cases.append({"id": f"case-{index + 1:04}", "question": users[-1],
                          "answer": messages[-1]["content"]})
        return cases
    items = json.loads(data_bytes)
    if not isinstance(items, list):
        raise ValueError("Expected JSON array or chat JSONL")
    return items


def evaluate(model, dataset_path: str | Path, output_path: str | Path, metadata: dict | None = None) -> dict:
    dataset_path = Path(dataset_path)
    data_bytes = dataset_path.read_bytes()
    items = _load_cases(data_bytes, dataset_path.suffix)
    if not items:
        raise ValueError("Expected nonempty held-out examples")
    results = []
    start = perf_counter()
    for item in items:
        if not all(k in item for k in ("id", "question", "answer")):
            raise ValueError("Every item needs id/question/answer")
        expected = str(item["answer"])
        response = model.answer(item["question"] + "\nReply with only the final answer, no explanation.")
        if parse_integer_answer(expected) is not None:
            correct = parse_integer_answer(response.text) == parse_integer_answer(expected)
        else:
            correct = normalize(response.text) == normalize(expected)
        results.append({"id": item["id"], "question": item["question"],
                        "expected": expected, "predicted": response.text,
                        "correct": correct, "latency_seconds": round(response.elapsed_seconds, 5)})
    count = len(results)
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model.model_id,
        "dataset_sha256": hashlib.sha256(data_bytes).hexdigest(),
        "n": count,
        "accuracy": sum(bool(r["correct"]) for r in results) / count,
        "wall_seconds": round(perf_counter() - start, 5),
        "limitations": "Small synthetic smoke benchmark; not a model-wide capability measure.",
        "metadata": metadata or {}, "items": results,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
