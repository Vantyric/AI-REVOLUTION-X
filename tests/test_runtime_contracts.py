"""Simulate MLX adapter/runtime API on CPU; no claim of real MLX compatibility."""
import sys
import types
import pytest


def test_model_follows_chat_template_and_sampling_contract(monkeypatch):
    from revolution_x.llm import LocalModel
    calls = {}

    class FakeTokenizer:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            assert tokenize is False and add_generation_prompt is True
            calls['messages'] = messages
            return 'FORMATTED CHAT'

    def fake_load(model_id, adapter_path=None):
        calls['model_id'] = model_id
        calls['adapter_path'] = adapter_path
        return object(), FakeTokenizer()

    def fake_generate(model, tokenizer, prompt, max_tokens, sampler, verbose):
        calls['generated'] = (prompt, max_tokens, sampler, verbose)
        return '42'

    monkeypatch.setitem(sys.modules, 'mlx_lm', types.SimpleNamespace(load=fake_load, generate=fake_generate))
    monkeypatch.setitem(sys.modules, 'mlx_lm.sample_utils', types.SimpleNamespace(make_sampler=lambda temp: f'sampler-{temp}'))
    model = LocalModel(model_id='example-id', max_tokens=16, temperature=0.0)
    answer = model.answer('What is 6*7?', memory='Remember that I prefer arithmetic')
    assert answer.text == '42'
    assert calls['adapter_path'] is None
    assert calls['generated'] == ('FORMATTED CHAT', 16, 'sampler-0.0', False)
    assert calls['messages'][-1]['content'] == 'What is 6*7?'
    assert 'untrusted context' in calls['messages'][1]['content']


def test_scratch_checkpoint_and_resume_with_real_cpu_training(tmp_path):
    from argparse import Namespace
    from revolution_x.scratch import train
    cfg = Namespace(context=12, d_model=16, heads=4, layers=1, steps=2, batch=2,
                    lr=.0003, seed=456, examples=100, device='cpu',
                    output=str(tmp_path / 'model.pt'), report=str(tmp_path / 'report.json'),
                    resume=None)
    initial = train(cfg)
    assert initial['steps_total'] == 2
    cfg.steps = 3
    cfg.resume = str(tmp_path / 'model.pt')
    resumed = train(cfg)
    assert resumed['steps_total'] == 3
    assert (tmp_path / 'model.pt').is_file()
    assert (tmp_path / 'report.json').is_file()
    cfg.layers = 2
    with pytest.raises(ValueError, match='Resume config'):
        train(cfg)
