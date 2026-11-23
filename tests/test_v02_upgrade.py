import json
from pathlib import Path
import sys
from revolution_x.power import arithmetic_answer, PowerAssistant

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / 'scripts'))
from build_v02_data import split_candidates, _payload, build
from score_v02 import evaluate_pair,score
import pytest


def test_splits_have_no_exact_semantic_key_reuse():
    groups=split_candidates(per_domain=30)
    keys=[tuple(r['semantic_key']) for rows in groups.values() for r in rows]
    assert len(keys)==len(set(keys))
    assert len(groups['test'])>=32
    assert all('answer' in r and 'question' in r for rows in groups.values() for r in rows)


def test_data_is_stable_and_refuses_overwrites(tmp_path):
    a=build(tmp_path,per_domain=30)
    b=build(tmp_path,per_domain=30)
    assert a==b
    examples=[json.loads(x) for x in (tmp_path/'train.jsonl').read_text().splitlines()]
    assert len(examples)>0
    assert examples[0]['messages'][-1]['role']=='assistant'
    (tmp_path/'train.jsonl').write_text('tampered')
    with pytest.raises(FileExistsError): build(tmp_path,per_domain=30)


def test_arithmetic_tool_strict_not_eval():
    assert arithmetic_answer('What is 17 × 23?')=='391'
    assert arithmetic_answer('احسب ١٧ × ٢٣؟')=='391'
    assert arithmetic_answer('18 / 12')=='3/2'
    assert arithmetic_answer('Calculate (12 + 3) * 4')=='60'
    assert arithmetic_answer('What is __import__("os").system("rm -rf /")?') is None
    assert arithmetic_answer('What is 2 ** 100?') is None
    assert arithmetic_answer('Which is stronger: 7 or 9?') is None


class FakeModel:
    def __init__(self): self.queries=[]
    def answer(self,prompt,history=None):
        self.queries.append(prompt)
        return type('Reply',(),{'text':'ok'})()


def test_tool_separated_from_model():
    model=FakeModel(); power=PowerAssistant(model)
    result=power.answer('What is 2+2?')
    assert (result.text,result.source)==('4','verified-arithmetic-tool')
    assert model.queries==[]
    result=power.answer('Explain transformers')
    assert result.source=='llm' and model.queries


def _report(adapter,answers):
    items=[{'id':str(i),'question':f'Q {i}', 'expected':'ok',
            'predicted':answer,'correct':answer=='ok'} for i,answer in enumerate(answers)]
    return {'model_id':'m','dataset_sha256':'same','items':items,
            'accuracy':sum(x['correct'] for x in items)/len(items),
            'metadata':{'max_tokens':128,'temperature':0,'adapter':adapter}}


def test_gate_never_promotes_regressing_adapter():
    base=_report(None,['ok']*120)
    tuned=_report('candidate',['']*3+['ok']*117)
    smoke_a=_report(None,['ok']*8)
    smoke_b=_report('candidate',['ok']*8)
    assert not score(base,tuned,smoke_a,smoke_b)['candidate_passes_screen']
    with pytest.raises(ValueError):
        another=_report('x',['ok']*120)
        another['items'][0]['question']='different'
        evaluate_pair(base,another)
