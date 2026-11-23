import json
from pathlib import Path
import pytest
from revolution_x.eval import evaluate


class FakeResponse:
    text = '42'
    elapsed_seconds = 0.01


class FakeModel:
    model_id = 'fake-test-model'
    def answer(self, question):
        return FakeResponse()


def test_evaluation_chat_jsonl_and_report(tmp_path):
    source = tmp_path / 'test.jsonl'
    source.write_text(json.dumps({'messages': [
        {'role': 'user', 'content': 'ما النتيجة؟'},
        {'role': 'assistant', 'content': '42'},
    ]}, ensure_ascii=False) + '\n')
    target = tmp_path / 'report.json'
    r = evaluate(FakeModel(), source, target, {'max_tokens': 64})
    assert r['accuracy'] == 1.0 and r['n'] == 1
    assert r['metadata']['max_tokens'] == 64
    assert json.loads(target.read_text())['dataset_sha256'] == r['dataset_sha256']


def test_evaluation_existing_json_qa_format(tmp_path):
    f = tmp_path / 'questions.json'
    f.write_text(json.dumps([{'id': 'x', 'question': '6*7', 'answer': '42'}]))
    assert evaluate(FakeModel(), f, tmp_path / 'report.json')['accuracy'] == 1.0


def test_evaluation_rejects_invalid_chat_data(tmp_path):
    f = tmp_path / 'test.jsonl'
    f.write_text(json.dumps({'messages': [{'role': 'assistant', 'content': '42'}]}) + '\n')
    with pytest.raises(ValueError):
        evaluate(FakeModel(), f, tmp_path / 'report.json')


def test_comparison_detects_incompatible_runs():
    import importlib.util
    file = Path(__file__).resolve().parents[1] / 'scripts' / 'compare_eval.py'
    spec = importlib.util.spec_from_file_location('compare_eval', file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    a = {'dataset_sha256': 'a', 'model_id': 'base', 'n': 10, 'accuracy': .6,
         'metadata': {'temperature': 0, 'max_tokens': 64, 'adapter': None}}
    b = {'dataset_sha256': 'a', 'model_id': 'base', 'n': 10, 'accuracy': .8,
         'metadata': {'temperature': 0, 'max_tokens': 64, 'adapter': 'some-adapter'}}
    assert m.compare(a, b)['accuracy_delta'] == pytest.approx(.2)
    b['dataset_sha256'] = 'not-the-same'
    with pytest.raises(ValueError):
        m.compare(a, b)
