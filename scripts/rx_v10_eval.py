"""Fresh v1.0 development generation with OS-isolated code scoring."""
import argparse
import fcntl
from pathlib import Path

import rx_v09_eval as evaluator
from rx_v09_public_code import score

def main():
    parser = argparse.ArgumentParser()
    for field in ("model", "data", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--max-tokens", type=int, default=384, choices=(384,))
    parser.add_argument("--batch", type=int, default=2, choices=(2,))
    args = parser.parse_args()
    if args.data.name != "development.json":
        parser.error("This entry point scores only exposed development")
    args.selection = None
    previous_grade = evaluator.grade
    def grade(row, prediction):
        if row.get("scorer") == "code":
            return score(prediction, row["answer"], row["tests"])
        return previous_grade(row, prediction)
    evaluator.grade = grade
    evaluator.__file__ = str(Path(__file__).resolve())
    # Only the companion grader path is inferred relative to the script file.
    with Path("runtime/v08/metal.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        evaluator.evaluate(args)

if __name__ == "__main__":
    main()
