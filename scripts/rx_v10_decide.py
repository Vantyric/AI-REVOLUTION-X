"""Compare the frozen development reports and audit strict-format losses."""
from pathlib import Path
import json
import re

from revolution_x.research import paired_comparison, write_json
from rx_v09_eval import DIGITS, grade

ROOT = Path("reports/v10")

def read(name):
    return json.loads((ROOT / name).read_text())

def content(row, original):
    prompt = row["prediction"].translate(DIGITS)
    if row["correct"]:
        return True
    if row["domain"] in {"trace", "math"}:
        explicit = re.findall(r"\\boxed\{([+-]?\d+)\}", prompt)
        terminal = re.search(r"(?<![\w.,])([+-]?\d+)\**[.!؟]?\s*$", prompt)
        return (explicit[-1] if explicit else terminal.group(1) if terminal else None) == str(row["answer"])
    if row["domain"] == "logic":
        final = re.search(r"(?:\*\*|[`( ])([A-D])(?:\*\*|[`) .\n])?\s*$", prompt)
        return bool(final and final.group(1) == row["answer"])
    if row["domain"] == "instructions":
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", prompt.strip(), flags=re.S | re.I)
        if fenced:
            return grade(original, fenced.group(1))
    return False

def main():
    base = read("base-development.json")
    rows = {row["id"]: row for row in json.loads(Path("runtime/v10/data/development.json").read_text())}
    scores = {}
    for name in ("base", "mean", "project"):
        result = read(f"{name}-development.json")
        paired = paired_comparison(base, result, seed=1010)
        eligible = paired["gain"] >= .05 and all(s["candidate"] >= s["base"] for s in paired["domains"].values())
        diagnostic = [row["id"] for row in result["items"] if not row["correct"] and content(row, rows[row["id"]])]
        scores[name] = {"strict": sum(row["correct"] for row in result["items"]), "n": len(result["items"]),
                        "comparison": paired, "eligible_on_primary": eligible, "posthoc_candidates": diagnostic}
    comparison = paired_comparison(read("mean-development.json"), read("project-development.json"), seed=1010)
    write_json(ROOT / "gradient-decision.json", {"scores": scores, "projection_vs_mean": comparison,
        "historical_retention_required_for_eligibility": True, "promoted": False,
        "diagnostic_scope": "Terminal/boxed number or letter and fenced JSON may recover content. Posthoc heuristic, not acceptance or proof of reasoning.",
        "locked_splits_evaluated": False})
    for arm, data in scores.items():
        print(arm, data["strict"], "/", data["n"], "primary eligible", data["eligible_on_primary"],
              "posthoc recoveries", len(data["posthoc_candidates"]))

if __name__ == "__main__":
    main()
