"""User-facing launcher. Import heavyweight ML libraries only on demand."""
import argparse
import json
import sys
from pathlib import Path
from . import __version__
from .doctor import save_inventory
from .llm import DEFAULT_MODEL, QUICK_TEST_MODEL, LocalModel
from .memory import MemoryStore


def _llm(args):
    return LocalModel(model_id=args.model, adapter_path=args.adapter,
                      max_tokens=args.max_tokens, temperature=args.temperature)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="revolution-x", description=f"AI REVOLUTION X v{__version__}")
    subs = parser.add_subparsers(dest="cmd", required=True)
    doctor = subs.add_parser("doctor", help="Read-only hardware inventory of THIS machine")
    doctor.add_argument("--output", default="reports/local_hardware.json")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", default=DEFAULT_MODEL, help=f"Default: {DEFAULT_MODEL}; quick test: {QUICK_TEST_MODEL}")
    common.add_argument("--adapter", default=None, help="Path to trained LoRA adapter directory")
    common.add_argument("--max-tokens", type=int, default=256)
    common.add_argument("--temperature", type=float, default=0.0)
    ask = subs.add_parser("ask", parents=[common], help="Run a local language model")
    ask.add_argument("--prompt", required=True)
    ask.add_argument("--use-memory", action="store_true", help="Explicitly include matching local notes")
    chat = subs.add_parser("chat", parents=[common], help="Interactive local model chat; type /exit")
    chat.add_argument("--use-memory", action="store_true")
    bench = subs.add_parser("bench", parents=[common], help="Run held-out QA smoke benchmark")
    bench.add_argument("--data", default="data/eval_smoke.json")
    bench.add_argument("--output", default="reports/qa_eval.json")
    rem = subs.add_parser("remember", help="Store a user-entered local note")
    rem.add_argument("note")
    rec = subs.add_parser("recall", help="Search stored notes by lexical overlap")
    rec.add_argument("query")
    fgt = subs.add_parser("forget", help="Delete a note from local memory by ID")
    fgt.add_argument("id", type=int)
    for p in (rem, rec, fgt):
        p.add_argument("--store", default="runtime/memory.sqlite3")
    args = parser.parse_args(argv)
    if args.cmd == "doctor":
        print(json.dumps(save_inventory(args.output), ensure_ascii=False, indent=2))
        print(f"Saved diagnostics to {args.output}")
        return 0
    if args.cmd in ("remember", "recall", "forget"):
        store = MemoryStore(args.store)
        if args.cmd == "remember":
            print(f"Saved local note ID {store.remember(args.note)}")
        elif args.cmd == "recall":
            for i, n in store.recall(args.query):
                print(f"{i}: {n}")
        else:
            print("Deleted" if store.forget(args.id) else "No note with that ID")
        return 0
    try:
        model = _llm(args)
    except Exception as exc:
        print(f"Model unavailable: {exc}", file=sys.stderr)
        return 2
    if args.cmd == "ask":
        memory = None
        if args.use_memory:
            found = MemoryStore().recall(args.prompt)
            memory = "\n".join(n for _, n in found)
        answer = model.answer(args.prompt, memory=memory)
        print(answer.text)
        print(f"\n[local generation: {answer.elapsed_seconds:.2f}s]", file=sys.stderr)
        return 0
    if args.cmd == "chat":
        history = []
        print(f"REVOLUTION-X v{__version__} (local). /exit to quit, /clear to clear this chat")
        while True:
            try:
                prompt = input("You> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if prompt.strip() == "/exit":
                break
            if prompt.strip() == "/clear":
                history.clear()
                continue
            if not prompt.strip():
                continue
            memory = None
            if args.use_memory:
                memory = "\n".join(n for _, n in MemoryStore().recall(prompt))
            try:
                result = model.answer(prompt, history=history, memory=memory)
                print("REVOLUTION-X>", result.text)
                history.extend([{"role": "user", "content": prompt},
                                {"role": "assistant", "content": result.text}])
            except Exception as exc:
                print(f"Generation failed: {exc}", file=sys.stderr)
        return 0
    if args.cmd == "bench":
        from .eval import evaluate
        out = evaluate(model, args.data, args.output,
                       {"temperature": args.temperature, "max_tokens": args.max_tokens,
                        "adapter": args.adapter})
        print(f"Accuracy: {out['accuracy']:.1%} on {out['n']} smoke cases; report: {args.output}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
