import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import pytest

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS))
from rx_v05_select import select
from rx_v05_confirm import confirm


def test_rejected_candidates_keep_final_test_unopened(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path/'configs').mkdir()
    (tmp_path/'configs/v05_experiment_plan.json').write_text(json.dumps({'final_confirmation':{}}))
    summary=tmp_path/'summary.json'
    summary.write_text(json.dumps({'candidates':{'failed':{'passes_dev_gate':False}}}))
    selection=tmp_path/'selection.json'
    frozen=select(summary,tmp_path,selection)
    assert frozen['checkpoint'] is None
    # Deliberately nonexistent test directory: confirmation must never read it.
    result=confirm(selection,tmp_path/'UNOPENED-TEST',tmp_path/'decision.json')
    assert result['final_test']=='sealed_no_eligible_candidate'
    assert not result['promoted']
    with pytest.raises(FileExistsError):
        select(summary,tmp_path,selection)


def test_acceptance_plan_cannot_change_after_selection(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path/'configs').mkdir()
    plan=tmp_path/'configs/v05_experiment_plan.json'
    plan.write_text('{}')
    selection=tmp_path/'selection.json'
    selection.write_text(json.dumps({'plan_sha256':hashlib.sha256(plan.read_bytes()).hexdigest(),
                                     'checkpoint':None}))
    plan.write_text('{"loosen_gate":true}')
    with pytest.raises(ValueError,match='changed after selection'):
        confirm(selection,tmp_path/'UNOPENED-TEST',tmp_path/'decision.json')
