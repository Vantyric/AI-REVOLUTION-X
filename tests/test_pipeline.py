"""Unit tests merged from the archived v0.1 plus new integration constraints."""
import importlib.util
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]


def load_script(filename):
    path = ROOT / 'scripts' / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_original_arabic_demo_size_unique_and_exact_answers():
    rows = load_script('prepare_arabic_data.py').examples()
    assert len(rows) == 120
    questions = [r['messages'][0]['content'] for r in rows]
    assert len(set(questions)) == 120
    assert all(row['messages'][-1]['content'].isdigit() for row in rows)


def test_arabic_splits_do_not_overlap(tmp_path):
    module = load_script('prepare_arabic_data.py')
    module.prepare(tmp_path)
    sets = []
    for split in ('train', 'valid', 'test'):
        rows = [json.loads(line) for line in (tmp_path / f'{split}.jsonl').read_text().splitlines()]
        sets.append({r['messages'][0]['content'] for r in rows})
    assert len(sets[0]) == 80 and len(sets[1]) == 20 and len(sets[2]) == 20
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])


def test_arabic_data_refuses_to_overwrite_modified_dataset(tmp_path):
    module = load_script('prepare_arabic_data.py')
    module.prepare(tmp_path)
    (tmp_path / 'test.jsonl').write_text('modified')
    import pytest
    with pytest.raises(FileExistsError):
        module.prepare(tmp_path)


def test_numeric_grader_fails_closed():
    from revolution_x.eval import parse_integer_answer
    assert parse_integer_answer('42') == 42
    assert parse_integer_answer('الجواب: 42.') == 42
    assert parse_integer_answer('Answer: -2') == -2
    assert parse_integer_answer('I think 42 or 43') is None


def test_default_model_spec_consistent():
    from revolution_x.llm import DEFAULT_MODEL, QUICK_TEST_MODEL
    cfg = json.loads((ROOT / 'configs/revolution_x.json').read_text())
    assert cfg['base_model'] == DEFAULT_MODEL
    assert cfg['quick_test_model'] == QUICK_TEST_MODEL
    assert 'Qwen3-4B-Instruct-2507' in DEFAULT_MODEL
