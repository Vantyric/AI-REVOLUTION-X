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


def test_shared_decoder_is_causal_at_each_recurrent_depth():
    torch=pytest.importorskip('torch')
    from revolution_x.architecture_lab import build_shared_decoder
    torch.manual_seed(808)
    model=build_shared_decoder(width=32,depth=3,shared=True).eval()
    original=torch.tensor([[1,2,3,4]])
    changed=torch.tensor([[1,2,3,99]])
    with torch.inference_mode():
        left=model(original)
        right=model(changed)
    assert torch.allclose(left[:,:-1],right[:,:-1],atol=1e-6)


def test_selection_uses_current_manifest_without_opening_confirmation(tmp_path,monkeypatch):
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    import rx_v08_manage as manager
    root=tmp_path/'runtime'
    reports=tmp_path/'reports'
    (root/'data-v3').mkdir(parents=True)
    reports.mkdir()
    (root/'data-v3/manifest.json').write_text(json.dumps({'files':{'confirmation.json':'fresh-confirm','final_locked.json':'fresh-final'}}))
    baseline={'dataset_sha256':'dev','model_revision':'base','checkpoint_sha256':None,'items':[
        {'id':'direct','domain':'direct','group':'a','correct':True},
        {'id':'calc','domain':'calc','group':'b','correct':False}]}
    candidate=copy.deepcopy(baseline)
    candidate['checkpoint_sha256']='weights'
    candidate['items'][1]['correct']=True
    (reports/'base-development.json').write_text(json.dumps(baseline))
    (reports/'candidate-development.json').write_text(json.dumps(candidate))
    monkeypatch.setattr(manager,'ROOT',root)
    monkeypatch.setattr(manager,'REPORTS',reports)
    manager.select()
    selected=json.loads((reports/'selection.json').read_text())
    assert selected['confirmation_sha256']=='fresh-confirm'
    assert selected['final_locked_sha256']=='fresh-final'
    assert selected['chosen']['checkpoint_sha256']=='weights'


def test_json_artifact_failure_preserves_a_retryable_destination(tmp_path):
    from revolution_x.research import write_json
    destination=tmp_path/'result.json'
    with pytest.raises(TypeError):write_json(destination,{'unsupported':object()})
    assert not destination.exists()
    write_json(destination,{'complete':True})
    assert json.loads(destination.read_text())=={'complete':True}


def test_json_artifact_never_replaces_existing_evidence(tmp_path):
    from revolution_x.research import write_json
    destination=tmp_path/'result.json'
    write_json(destination,{'original':True})
    with pytest.raises(FileExistsError):write_json(destination,{'replacement':True})
    assert json.loads(destination.read_text())=={'original':True}
