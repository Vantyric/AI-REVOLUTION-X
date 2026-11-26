import pytest


def test_modern_scratch_causality_and_grouped_key_shape():
    torch=pytest.importorskip('torch')
    from revolution_x.modern_scratch import build_modern_decoder
    torch.manual_seed(909)
    model=build_modern_decoder()
    left=torch.tensor([[2,4,6,8]])
    right=torch.tensor([[2,4,6,99]])
    with torch.inference_mode():
        assert torch.allclose(model(left)[:,:3],model(right)[:,:3],atol=1e-6)
    assert model.blocks[0].k.weight.shape==(32,64)
    shared=build_modern_decoder(shared=True)
    assert sum(p.numel() for p in shared.parameters())<sum(p.numel() for p in model.parameters())
