"""Offline PEFT loader/forward compatibility on a tiny randomly initialized Qwen3."""
import json
import os
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1')


def main():
    import numpy as np
    import torch
    import peft
    import accelerate
    from transformers import Qwen3Config,Qwen3ForCausalLM
    import transformers
    from safetensors.numpy import save_file
    from revolution_x.adapter_export import export
    from revolution_x.research import write_json
    torch.set_num_threads(2);torch.manual_seed(909)
    config=Qwen3Config(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=32)
    model=Qwen3ForCausalLM(config).float().eval()
    source=Path('runtime/v09/peft-integration-fixture');source.mkdir(exist_ok=False)
    rng=np.random.default_rng(909)
    a=rng.normal(0,.03,(32,4)).astype('float32');b=rng.normal(0,.02,(4,32)).astype('float32')
    module='model.layers.1.self_attn.q_proj'
    save_file({module+'.lora_a':a,module+'.lora_b':b},str(source/'fixture.safetensors'))
    write_json(source/'adapter_config.json',{'fine_tune_type':'lora','num_layers':1,'lora_parameters':{'rank':4,'scale':8,'dropout':0}})
    export(source/'fixture.safetensors',source/'peft')
    x=torch.randn(5,32)
    with torch.inference_mode():before=model.model.layers[1].self_attn.q_proj(x).clone()
    adapted=peft.PeftModel.from_pretrained(model,source/'peft',local_files_only=True).eval()
    with torch.inference_mode():
        actual=adapted.base_model.model.model.layers[1].self_attn.q_proj(x)
        expected=before+(x@torch.from_numpy(a)@torch.from_numpy(b))*8
    error=float(torch.max(torch.abs(actual-expected)))
    assert torch.allclose(actual,expected,atol=1e-6,rtol=1e-5)
    write_json('reports/v09/peft-loader-compatibility.json',{'tiny_qwen3_peft_forward_match':True,
        'max_absolute_projection_error':error,'full_qwen4b_tested':False,'linux_cuda_tested':False,
        'versions':{'peft':peft.__version__,'accelerate':accelerate.__version__,'transformers':transformers.__version__,'torch':torch.__version__},
        'isolated_dependency_target':'runtime/v09/portable-compat-packages','main_training_dependencies_changed':False,
        'limits':'Random tiny CPU model validates tensor names, orientation, loading and scale. It does not establish full model quality, cross-quantization equivalence or external GPU compatibility.'})
    print('Actual PEFT loader and forward mapping passed; max error',error,flush=True)


if __name__=='__main__':main()
