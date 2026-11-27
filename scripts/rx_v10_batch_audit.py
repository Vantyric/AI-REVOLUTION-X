"""Compare visible-token streams after aligning API stop-token conventions."""
import json
from pathlib import Path
from revolution_x.research import file_sha256, write_json

def main():
    path = Path("reports/v10/native-batch.json")
    raw = json.loads(path.read_text())
    # This upstream revision's EOS IDs are recorded in its generation config.
    # mlx-lm stream exposes the terminal stop token, batch omits it.
    eos = {151643, 151645}
    serial = raw["results"]["serial"]
    batch = raw["results"]["batch4"]
    pairs = []
    for left, right in zip(serial, batch, strict=True):
        assert left["id"] == right["id"]
        a = left["tokens"]
        a = a[:-1] if a and a[-1] in eos else a
        pairs.append({"id": left["id"], "visible_tokens_match": a == right["tokens"],
                      "text_match": left["text"] == right["text"]})
    result = {"raw_report_sha256": file_sha256(path), "raw_token_matches": raw["exact_token_matches"],
              "aligned_token_matches": sum(row["visible_tokens_match"] for row in pairs),
              "text_matches": sum(row["text_match"] for row in pairs), "n": len(pairs), "items": pairs,
              "activation": False, "decision": "Observed mixed batches were slower and consumed more allocator memory."}
    write_json("reports/v10/native-batch-aligned.json", result)
    print(result["aligned_token_matches"], "/", len(pairs), "visible-token matches")

if __name__ == "__main__":
    main()
