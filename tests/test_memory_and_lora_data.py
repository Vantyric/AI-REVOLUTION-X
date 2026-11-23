import importlib.util
from pathlib import Path
import pytest
from revolution_x.memory import MemoryStore

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    file = ROOT / 'scripts' / name
    spec = importlib.util.spec_from_file_location(file.stem, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_memory_store_local_lifecycle(tmp_path):
    store = MemoryStore(tmp_path / 'memory.sqlite3')
    id = store.remember('We use a local Mac and MLX for REVOLUTION X')
    assert store.recall('MLX Mac')[0][0] == id
    assert store.forget(id) is True
    assert store.recall('MLX') == []
    assert store.forget(id) is False


def test_demo_chat_data_manifest_and_leakage(tmp_path):
    prep = script('prepare_lora_data.py')
    valid = script('validate_lora_data.py')
    prep.prepare(tmp_path, count=80)
    r = valid.validate(tmp_path)
    assert sum(v['count'] for v in r.values()) == 80
    # A copied train item in test must raise, not pass validation.
    train_line = (tmp_path / 'train.jsonl').read_text().splitlines()[0]
    with (tmp_path / 'test.jsonl').open('a') as f:
        f.write(train_line + '\n')
    with pytest.raises(ValueError):
        valid.validate(tmp_path)


def test_abstain_on_underlength_memory(tmp_path):
    store = MemoryStore(tmp_path / 'memory.sqlite3')
    with pytest.raises(ValueError):
        store.remember('')
