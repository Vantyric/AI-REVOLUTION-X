import copy
import importlib.util
import json
from pathlib import Path
import pytest

from revolution_x.data_factory import DataFactory
from revolution_x.research import paired_comparison


def example(identifier='one', split='train', prompt='اكتب العدد الأكبر من 18 و26'):
    return {'id':identifier,'group':identifier,'split':split,'source':'local',
            'domain':'numbers','difficulty':1,'language':'ar','answer':'26',
            'messages':[{'role':'user','content':prompt}]}


def factory():
    return DataFactory({'local':{'license':'MIT','url':'local-author'}})


def test_data_factory_rejects_unverified_leaked_and_sensitive_records():
    data=factory()
    assert data.admit(example(),lambda row:True)
    assert not data.admit(example('two'),lambda row:True)
    assert not data.admit(example('three',prompt='Contact owner@example.org'),lambda row:True)
    assert not data.admit(example('four',prompt='A different valid example'),lambda row:False)
    reasons={row['reason'] for row in data.rejections}
    assert reasons=={'exact_duplicate_or_exposed_prompt','sensitive_pattern','reference_verification_failed'}


def test_group_cannot_cross_splits_even_with_different_prompts():
    data=factory()
    assert data.admit(example(),lambda row:True)
    assert not data.admit(example(split='confirmation',prompt='Choose another thing'),lambda row:True)
    assert data.rejections[-1]['reason']=='group_crosses_splits'


def test_paired_stats_preserve_groups_and_refuse_changed_datasets():
    base={'dataset_sha256':'same','items':[
        {'id':'a','group':'family','domain':'math','correct':False},
        {'id':'b','group':'family','domain':'math','correct':True}]}
    tuned=copy.deepcopy(base)
    tuned['items'][0]['correct']=True
    result=paired_comparison(base,tuned,resamples=200)
    assert result['gain']==0.5 and result['groups']==1
    tuned['dataset_sha256']='changed'
    with pytest.raises(ValueError):paired_comparison(base,tuned)


def test_number_grading_does_not_credit_an_intermediate_number():
    import sys
    scripts=Path(__file__).resolve().parents[1]/'scripts'
    sys.path.insert(0,str(scripts))
    from rx_v08_eval import grade
    row={'scorer':'number','answer':'23','domain':'math'}
    assert grade(row,'نحسب ٢٣.\nFinal: ٢٣')
    assert not grade(row,'The intermediate value is 23.\nFinal: 24')
    assert not grade(row,'Perhaps 23 or 24')


def test_ambiguous_final_line_and_json_boolean_are_not_credited():
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from rx_v08_eval import grade
    assert not grade({'scorer':'number','answer':'23'},'Final: 23 or 24')
    assert not grade({'scorer':'json','answer':{'approved':True}},'{"approved":1}')
