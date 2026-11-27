import os
import pytest
pytestmark=pytest.mark.skipif(os.getenv('RX_V09_METAL')!='1',reason='Explicit local Metal check')


def test_token_kl_zero_reference_gradient_and_positive_mass_change():
    import mlx.core as mx
    from revolution_x.preservation import reference_bins,reference_kl
    teacher=mx.array([[1.,2.,-1.,4.,0.,3.]])
    ids,reference=reference_bins(teacher,k=3)
    objective=lambda values:reference_kl(values,ids,reference)
    assert abs(float(objective(teacher)))<1e-6
    assert float(mx.max(mx.abs(mx.grad(objective)(teacher))))<1e-6
    changed=teacher+mx.array([[0.,0.,0.,1.,0.,0.]])
    assert float(objective(changed))>1e-4


def test_coarsened_reference_cannot_detect_redistribution_within_residual_bin():
    import mlx.core as mx
    from revolution_x.preservation import reference_bins,reference_kl
    teacher=mx.array([[0.,1.,2.,5.]])
    ids,reference=reference_bins(teacher,k=1)
    changed=mx.array([[2.,0.,1.,5.]])
    assert abs(float(reference_kl(changed,ids,reference)))<1e-6
    assert float(mx.max(mx.abs(mx.softmax(teacher)-mx.softmax(changed))))>.01
