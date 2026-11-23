"""Offline tests; do not run model training or depend on MLX."""
import importlib.util
import json
from pathlib import Path
import random
import pytest

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'

def mod(name):
    spec=importlib.util.spec_from_file_location(name,SCRIPTS/f'{name}.py')
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj

p=mod('rx_v04_prepare')
s=mod('rx_v04_score')

@pytest.mark.parametrize('family',p.FAMILIES)
def test_python_reference_executes(family):
    code=p.make_code(family,random.Random(42))
    assert p.executed_output(code).lstrip('-').isdigit()
    assert all(term not in code for term in ('import ', 'open(', 'subprocess', 'eval(', 'exec('))


def fake_retention(dir):
    dir.mkdir()
    train=[{'messages':[{'role':'system','content':'base'},
                        {'role':'user','content':f'Question {i}'},
                        {'role':'assistant','content':str(i)}]} for i in range(260)]
    (dir/'train.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in train))


def test_prepare_deterministic_and_nonoverlapping(tmp_path):
    prev=tmp_path/'prev';fake_retention(prev)
    output=tmp_path/'out'
    c={'train':2,'valid':2,'test':2}
    manifest=p.prepare(output,prev,per_family=c)
    assert manifest['retention_count']==240
    assert manifest['dataset']['train.jsonl']['count']==260
    assert len(json.loads((output/'valid_qa.json').read_text()))==20
    assert len(json.loads((output/'test_qa.json').read_text()))==20
    assert p.prepare(output,prev,per_family=c)==manifest
    sets={}
    for split in ('train','valid','test'):
        rows=[json.loads(line) for line in (output/f'{split}.jsonl').read_text().splitlines()]
        # only generated code examples, not old retention data
        sets[split]={r['messages'][1]['content'] for r in rows if '```python' in r['messages'][1]['content']}
    assert not (sets['train']&sets['valid'] or sets['train']&sets['test'] or sets['valid']&sets['test'])
    (output/'train.jsonl').write_text('tamper')
    with pytest.raises(FileExistsError):p.prepare(output,prev,per_family=c)


def report(corrects, *, tuned=False, answers=None):
    answers=answers or ['1']*len(corrects)
    rows=[{'id':str(i),'question':f'Q{i}','expected':'1','predicted':ans,'correct':flag}
          for i,(flag,ans) in enumerate(zip(corrects,answers))]
    return {'n':len(rows),'model_id':'M','dataset_sha256':'a',
            'accuracy':sum(corrects)/len(corrects),
            'metadata':{'temperature':0,'max_tokens':160,'adapter':'candidate' if tuned else None},
            'items':rows}


def test_score_improvement_and_regressions():
    base=report([True,True,False,False])
    tuned=report([True,True,True,False],tuned=True)
    result=s.analyze(base,tuned)
    assert result['improvements']==['2'] and result['regressions']==[]
    assert result['baseline_correct']==2 and result['candidate_correct']==3
    invalid=report([True,True,False,False],tuned=True, answers=['1','','1','<tool_call>'])
    assert s.analyze(base,invalid)['invalid_output_ids']==['1','3']


def test_mismatch_rejected():
    base=report([True,False]);tuned=report([True,True],tuned=True)
    tuned['items'][0]['question']='different'
    with pytest.raises(ValueError):s.analyze(base,tuned)
    tuned=report([True,True],tuned=True)
    tuned['metadata']['temperature']=0.5
    with pytest.raises(ValueError):s.analyze(base,tuned)


def test_score_stays_unpromoted(tmp_path):
    pairs={}
    for label in ('python_valid','retention','smoke'):
        base=report([True,False]*5)
        tuned=report([True,True]*5,tuned=True)
        f=tmp_path/f'{label}-base.json';g=tmp_path/f'{label}-tuned.json'
        f.write_text(json.dumps(base));g.write_text(json.dumps(tuned))
        pairs[label]=(f,g)
    summary=tmp_path/'summary.json'
    out=s.score(pairs,summary)
    assert out['validation_candidate_passes']
    assert not out['promoted']
    with pytest.raises(FileExistsError):s.score(pairs,summary)


def test_bad_retention_rejected(tmp_path):
    path=tmp_path/'missing'
    with pytest.raises(FileNotFoundError):p.prepare(tmp_path/'out',path,per_family={'train':1,'valid':1,'test':1})
