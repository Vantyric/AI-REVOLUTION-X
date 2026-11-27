"""Plot the recorded Scratch and inference comparisons for the release."""
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "runtime/v10/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def read(path):
    return json.loads(Path(path).read_text())

def main():
    data = read("runtime/v10/scratch-boundary/decision.json")
    baseline = read("reports/v10/native-batch.json")["modes"]
    bucket = read("reports/v10/native-batch-bucketed.json")
    output = Path("docs/measurements/v10")
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.2, 4.6), layout="constrained")
    for seed, run in data["runs"].items():
        left.plot([0, 1], [100 * run["baseline"]["correct"] / 384, 100 * run["candidate"]["correct"] / 384],
                  marker="o", alpha=.85, label=seed.replace("-", " "))
    left.set(xticks=[0, 1], xticklabels=["Copy maps", "Boundary copy"], ylim=(0, 106),
             ylabel="Exact correctness (%)", title="Scratch • 384 fresh long sequences")
    left.legend(loc="lower right")
    left.grid(axis="y", color="#dddddd")
    labels = ["Serial", "Mixed batch", "Length bucket"]
    values = [*(r["seconds"] for r in baseline), bucket["seconds"]]
    bars = right.bar(labels, values, color=["#336cc1", "#9d673c", "#137a64"])
    right.bar_label(bars, labels=[f"{v:.1f} s" for v in values], padding=5)
    right.set(ylim=(0, max(values)*1.18), ylabel="End-to-end wall time (seconds)", title="Metal • 32 request throughput pilot")
    right.grid(axis="y", color="#dddddd")
    right.set_axisbelow(True)
    fig.savefig(output / "research-preview.png", dpi=160)
    fig.savefig(output / "research-preview.pdf")
    plt.close(fig)

if __name__ == "__main__":
    main()
