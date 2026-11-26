"""Explicit single-label routing, with no tool dispatch."""
import argparse
import json
import os
from pathlib import Path

POLICY = ("Route this request. Reply with exactly one label. ASK if essential input or "
          "the referenced attachment is missing. Otherwise LOOKUP for a live fact or "
          "information that must be retrieved from an external source. CALC for an "
          "explicit request for a numerical calculation with sufficient inputs. "
          "DIRECT for everything else, including explaining a method or using supplied text.")
LABELS = frozenset({'ASK', 'LOOKUP', 'CALC', 'DIRECT'})


def main(argv=None):
    parser = argparse.ArgumentParser(description='Classify a request without executing a tool')
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--adapter', required=True, type=Path)
    parser.add_argument('prompt')
    args = parser.parse_args(argv)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    from mlx_lm import generate, load
    from revolution_x.sft import render_chat

    model, tokenizer = load(str(args.model.resolve(strict=True)),
                            adapter_path=str(args.adapter.resolve(strict=True)))
    messages = [{'role': 'system', 'content': POLICY}, {'role': 'user', 'content': args.prompt}]
    prompt = render_chat(tokenizer, messages, add_generation_prompt=True)
    if len(prompt) > 2048:
        parser.error('Input exceeds the 2048-token budget')
    result = generate(model, tokenizer, prompt=prompt, max_tokens=8, verbose=False).strip()
    label = result if result in LABELS else None
    print(json.dumps({'route': label, 'source': 'model'}))
    return 0 if label is not None else 3
