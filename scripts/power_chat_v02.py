#!/usr/bin/env python3
"""Optional tool-augmented chat for existing REVOLUTION-X; base model untouched."""
import argparse
from revolution_x.llm import DEFAULT_MODEL, LocalModel
from revolution_x.power import PowerAssistant


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',default=DEFAULT_MODEL)
    p.add_argument('--adapter',default=None)
    p.add_argument('--max-tokens',type=int,default=256)
    a=p.parse_args()
    bot=PowerAssistant(LocalModel(model_id=a.model,adapter_path=a.adapter,max_tokens=a.max_tokens))
    history=[]
    print('REVOLUTION-X v0.2 tool-assisted (local); /exit quit, /clear reset')
    print('Note: arithmetic tool answers are NOT model-weight improvements.')
    while True:
        try: prompt=input('You> ')
        except (KeyboardInterrupt,EOFError):
            print();break
        if prompt.strip()=='/exit': break
        if prompt.strip()=='/clear': history.clear();continue
        if not prompt.strip(): continue
        try:
            reply=bot.answer(prompt,history=history)
            print(f'REVOLUTION-X> {reply.text}\n[source: {reply.source}]')
            # Keep only safe assistant language-model turns; arithmetic tool not a model turn.
            if reply.source in ('llm','llm-format-retry'):
                history.extend([{'role':'user','content':prompt}, {'role':'assistant','content':reply.text}])
                history=history[-8:]
        except Exception as e:
            print(f'Generation error: {e}')

if __name__=='__main__':main()
