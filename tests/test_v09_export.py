import pytest
from revolution_x.adapter_export import map_tensors


def test_mlx_to_peft_preserves_linear_update_and_direct_scale():
    np=pytest.importorskip('numpy')
    rng=np.random.default_rng(909)
    a=rng.normal(size=(12,4)).astype('float32');b=rng.normal(size=(4,9)).astype('float32')
    module='model.layers.1.self_attn.q_proj'
    tensors,config=map_tensors({module+'.lora_a':a,module+'.lora_b':b},8)
    left=tensors['base_model.model.'+module+'.lora_A.weight']
    right=tensors['base_model.model.'+module+'.lora_B.weight']
    delta=(right@left)*(config['lora_alpha']/config['r'])
    assert np.allclose(delta,(a@b).T*8,atol=1e-5)
    assert config['lora_alpha']==32 and config['r']==4


def test_mlx_export_refuses_partial_and_unknown_adapter_shapes():
    np=pytest.importorskip('numpy')
    with pytest.raises(ValueError,match='pair'):
        map_tensors({'model.layers.1.self_attn.q_proj.lora_a':np.zeros((12,4),dtype='float32')},8)
    with pytest.raises(ValueError,match='Unsupported tensor'):
        map_tensors({'unknown':np.zeros((12,4),dtype='float32')},8)
