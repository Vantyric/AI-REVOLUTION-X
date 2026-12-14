"""Fixtures contain no confirmation data and cannot execute generated code."""
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rx_v12_data import build,expr,judge
from rx_v12_route import bounds,featurize

def test_bounded_oracle():
    for text in ['x.__class__','x**x','foo(x)','[x]*999','x/2','True','2<<12','99999','x%0']:
        with pytest.raises((ValueError,KeyError,ZeroDivisionError)):expr(text,2)
    assert expr('(x+9)//2',-10)==-1

def test_case_count_and_group_separation():
    dev=build('dev',6,1200)
    tr=build('train',40,1203,True)
    assert len(dev)==240 and len({r['family'] for r in dev})==40
    assert not {r['family'] for r in tr}&{r['family'] for r in dev}
    assert all(judge(r,r['answer'])['primary'] for r in tr+dev)
    assert sum(r['answer']=='1' for r in tr if r['family']=='xor_div')==20

def test_answer_not_in_features():
    r=build('dev',1,1200)[0]
    assert featurize(r)==featurize({'prompt':r['prompt']})

def test_contract_separation():
    r=dict(domain='math',answer='47')
    assert judge(r,'RESULT: 47')['semantic']
    assert not judge(r,'RESULT: 47')['primary']
    assert judge(r,'foo\nRESULT: 47','short')['primary']
    assert not judge(r,'47\n48')['semantic']
    assert not judge(r,'47\nFinal: 0')['primary']

def test_execution_verifier():
    r=next(x for x in build('dev',1,1200) if x['family']=='square')
    assert judge(r,r['answer'].replace('x*x','(x*x)'))['execution']
    assert not judge(r,'x+1')['execution']

def test_grouped_difference():
    assert bounds([1,1],[1,1],[1,2]) is None
    assert bounds([1,0],[0,1],[1,2])==[-100.,100.]

