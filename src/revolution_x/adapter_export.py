"""Lossless Qwen3 MLX LoRA tensor mapping to a research-only PEFT checkpoint."""
import json
from pathlib import Path
import re
from .research import file_sha256,write_json

PATTERN=re.compile(r'^model\.layers\.(\d+)\.(self_attn\.[qkvo]_proj|mlp\.(?:gate|up|down)_proj)\.lora_([ab])$')


def map_tensors(tensors,scale):
    import numpy as np
    if not 0<float(scale)<=32:raise ValueError('Invalid direct MLX scale')
    groups={}
    for key,value in tensors.items():
        match=PATTERN.fullmatch(key)
        if not match or value.ndim!=2 or value.dtype not in (np.dtype('float32'),np.dtype('float16')):
            raise ValueError('Unsupported tensor name, shape or dtype')
        module=key.rsplit('.lora_',1)[0]
        groups.setdefault(module,{})[match[3]]=value
    if not groups:raise ValueError('Empty adapter')
    converted={};ranks=set()
    for module,pair in groups.items():
        if set(pair)!={'a','b'}:raise ValueError('Missing LoRA pair')
        a,b=pair['a'],pair['b']
        if a.shape[1]!=b.shape[0]:raise ValueError('Incompatible LoRA rank')
        ranks.add(a.shape[1])
        converted['base_model.model.'+module+'.lora_A.weight']=np.ascontiguousarray(a.T)
        converted['base_model.model.'+module+'.lora_B.weight']=np.ascontiguousarray(b.T)
    if len(ranks)!=1:raise ValueError('Mixed ranks require a different export recipe')
    rank=ranks.pop()
    if rank not in (4,8,16):raise ValueError('Unsupported rank')
    config={'base_model_name_or_path':'Qwen/Qwen3-4B-Instruct-2507','revision':None,
        'peft_type':'LORA','task_type':'CAUSAL_LM','r':rank,'lora_alpha':float(scale)*rank,
        'lora_dropout':0.0,'bias':'none','fan_in_fan_out':False,'inference_mode':True,
        'use_rslora':False,'use_dora':False,'target_modules':sorted(groups)}
    return converted,config


def export(checkpoint,output):
    from safetensors.numpy import load_file,save_file
    import numpy as np
    checkpoint,output=Path(checkpoint),Path(output)
    source_config=json.loads(checkpoint.with_name('adapter_config.json').read_text())
    if source_config['fine_tune_type']!='lora':raise ValueError('Only additive LoRA is supported')
    source=load_file(str(checkpoint))
    converted,config=map_tensors(source,source_config['lora_parameters']['scale'])
    output.mkdir(parents=True,exist_ok=False)
    target=output/'adapter_model.safetensors'
    save_file(converted,str(target))
    restored=load_file(str(target))
    for key,value in source.items():
        module,part=key.rsplit('.lora_',1)
        target_key='base_model.model.'+module+'.lora_'+part.upper()+'.weight'
        if not np.array_equal(restored[target_key].T,value):raise ValueError('Exported tensor changed')
    write_json(output/'adapter_config.json',config)
    manifest={'source_sha256':file_sha256(checkpoint),'export_sha256':file_sha256(target),
        'tensor_count':len(source),'lossless_tensor_mapping':True,'mlx_direct_scale':source_config['lora_parameters']['scale'],
        'peft_alpha_over_rank':config['lora_alpha']/config['r'],'scope':'research','promoted':False,
        'license':'Apache-2.0','full_model_linux_cuda_tested':False,
        'limits':'PEFT file/tensor mapping only. The MLX quantized base differs numerically from upstream floating weights. Pin the upstream base revision and validate the complete model before deployment.'}
    write_json(output/'export-manifest.json',manifest)
    (output/'README.md').write_text('# Experimental PEFT mapping\n\nNot approved for deployment.\n\n'+manifest['limits']+'\n')
    return manifest
