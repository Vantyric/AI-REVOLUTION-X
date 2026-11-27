import importlib.util
import json
from pathlib import Path
import pytest
from revolution_x.sft import target_positions, encode_chat, INSTRUCT_TEMPLATE


def test_padding_and_prompt_never_supervised():
    assert target_positions(5, 9, 33) == [5,6,7,8]
    assert 9 not in target_positions(5, 9, 33)
    for args in ((0,9,33),(9,9,33),(5,34,33)):
        with pytest.raises(ValueError):
            target_positions(*args)


class FakeTokenizer:
    def apply_chat_template(self, messages, **kw):
        assert kw['chat_template'] == INSTRUCT_TEMPLATE
        prefix = [1,2,3,4]
        return prefix+[5,6,7] if messages[-1]['role'] == 'assistant' else prefix


def test_prefix_alignment_and_truncation_guard():
    messages = [{'role':k,'content':'x'} for k in ('system','user','assistant')]
    assert encode_chat(FakeTokenizer(),messages) == ([1,2,3,4,5,6,7],4)
    with pytest.raises(ValueError,match='truncation'):
        encode_chat(FakeTokenizer(),messages,6)
    with pytest.raises(ValueError,match='single-turn'):
        encode_chat(FakeTokenizer(),messages[1:])


def test_generated_manifest_split_integrity():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root/'data/lora_v05/manifest.json').read_text())
    import hashlib
    for name, info in manifest['files'].items():
        payload = root / 'data/lora_v05' / name
        if not payload.is_file() and name in {'test.jsonl', 'test_qa.json'}:
            # Public source exports contain hashes/provenance but omit private test payloads.
            continue
        assert hashlib.sha256(payload.read_bytes()).hexdigest() == info['sha256']
    rows = [json.loads(s) for s in (root/'data/lora_v05/provenance.jsonl').read_text().splitlines()]
    for key in ('semantic_instance_sha256','structure_sha256','code_sha256'):
        split = {s:{r[key] for r in rows if r['split']==s} for s in ('train','valid','test')}
        assert not split['train'] & split['valid']
        assert not split['train'] & split['test']
        assert not split['valid'] & split['test']
    assert {r['family'] for r in rows if r['split']=='test'} - {r['family'] for r in rows if r['split']=='train'} == {'squares','product'}


def test_reference_and_wrapper_semantics():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('rx_v05_prepare', root/'scripts/rx_v05_prepare.py')
    mod = importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    for family in mod.FAMILIES+mod.UNSEEN:
        code = mod.program(family,(4,7,8,11))
        answer = mod.execute_reference(code)
        for split in ('valid','test'):
            assert mod.execute_reference(mod.wrap(code,split)) == answer
