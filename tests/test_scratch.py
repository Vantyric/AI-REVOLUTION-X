import math
import torch
from revolution_x.scratch import TinyConfig, build_model, create_data


def test_causal_forward_shape_and_gradients():
    torch.manual_seed(123)
    cfg = TinyConfig(context=16, d_model=32, n_heads=4, n_layers=1)
    model = build_model(cfg)
    model.eval()
    x = torch.randint(0, 255, (2, 12))
    result = model(x)
    assert result.shape == (2, 12, 256)
    loss = result.mean()
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())


def test_causal_no_future_information_leak():
    torch.manual_seed(123)
    cfg = TinyConfig(context=16, d_model=32, n_heads=4, n_layers=1)
    model = build_model(cfg).eval()
    x = torch.tensor([[1, 2, 3, 4, 5, 6]])
    y = torch.tensor([[1, 2, 3, 100, 120, 200]])
    with torch.no_grad():
        logits_x = model(x)
        logits_y = model(y)
    assert torch.allclose(logits_x[:, :3], logits_y[:, :3], atol=1e-5)


def test_scratch_data_deterministic_and_splits():
    a = create_data(seed=7, total=100)
    b = create_data(seed=7, total=100)
    assert a == b
    assert all(a[k] for k in ('train', 'valid', 'test'))
    split_lines = [set(a[k].splitlines()) for k in ('train', 'valid', 'test')]
    assert not (split_lines[0] & split_lines[1] or split_lines[1] & split_lines[2] or split_lines[0] & split_lines[2])
