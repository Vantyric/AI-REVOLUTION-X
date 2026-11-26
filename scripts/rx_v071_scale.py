"""Preserve the original checkpoint and materialize a scaled LoRA contribution."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def scale(source, destination, factor):
    import mlx.core as mx
    if not 0 < factor < 1:
        raise ValueError('Expected a scale strictly between zero and one')
    config_file=source.parent/'adapter_config.json'
    config=json.loads(config_file.read_text())
    if config['fine_tune_type']!='lora':
        raise ValueError('Only additive LoRA supported')
    weights=mx.load(str(source))
    targets=[name for name in weights if name.endswith('.lora_b')]
    if not targets or any(not name.endswith(('.lora_a','.lora_b')) for name in weights):
        raise ValueError('Unexpected tensor layout')
    for name in targets:
        current=weights[name]
        weights[name]=(current.astype(mx.float32)*factor).astype(current.dtype)
    mx.eval(weights)
    destination.mkdir(parents=True,exist_ok=False)
    (destination/'adapter_config.json').write_bytes(config_file.read_bytes())
    output=destination/'adapters.safetensors'
    mx.save_safetensors(str(output),weights)
    digest=lambda p:sha256(p.read_bytes()).hexdigest()
    (destination/'derivation.json').write_text(json.dumps({
        'source_sha256':digest(source),'factor':factor,'checkpoint_sha256':digest(output),
        'configuration_sha256':digest(config_file),'transformed_tensors':targets},indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('destination',type=Path)
    p.add_argument('--factor',type=float,required=True)
    a=p.parse_args()
    scale(a.source,a.destination,a.factor)
