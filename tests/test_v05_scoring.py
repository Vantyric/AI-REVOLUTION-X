import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('v05_score',Path(__file__).resolve().parents[1]/'scripts/rx_v05_score.py')
score=importlib.util.module_from_spec(spec);spec.loader.exec_module(score)


def report(correct, candidate=False):
    return {'model_id':'M','dataset_sha256':'D','prompt_tokens_sha256':'P','n':len(correct),
        'metadata':{'adapter':'C' if candidate else None,'temperature':0,'max_tokens':160,
                    'seed':505,'legacy_suffix':False,'chat_template_sha256':'T'},
        'items':[{'id':str(i),'question':f'q{i}','expected':'1','predicted':'1' if c else '0',
                  'correct':c,'invalid':False} for i,c in enumerate(correct)]}


def test_paired_gains_and_regressions_accounted_separately():
    result=score.paired(report([True,False,False]),report([False,True,True],True))
    assert result['improvements']==['1','2'] and result['regressions']==['0']
    assert result['net_gain']==1
    assert result['one_sided_exact_p_unadjusted']==0.5


def test_comparison_rejects_different_actual_prompt_tokens():
    base=report([True]);candidate=report([True],True)
    candidate['prompt_tokens_sha256']='changed-system-prompt'
    with pytest.raises(ValueError,match='prompt_tokens'):
        score.paired(base,candidate)


def test_no_evidence_is_not_significant():
    result=score.paired(report([True,False]),report([True,False],True))
    assert result['one_sided_exact_p_unadjusted']==1
    assert result['net_gain']==0
