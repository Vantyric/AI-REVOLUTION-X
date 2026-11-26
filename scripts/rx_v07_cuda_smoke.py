"""Run the installed serving backend against a full provisioned Linux CUDA model."""
import argparse
import json
import os
from pathlib import Path
import platform
from time import perf_counter

from revolution_x.serving import TransformersBackend


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    if platform.system()!='Linux':
        p.error('This acceptance check requires Linux')
    if a.output.exists():
        raise FileExistsError(a.output)
    os.environ.update(RX_REQUIRE_CUDA='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    start=perf_counter()
    model=TransformersBackend(str(a.model.resolve(strict=True)),64)
    loaded=perf_counter()-start
    assert model.model.device.type=='cuda'
    replies=[]
    for question in ('Reply with only the result: 6*7.', 'اكتب كلمة واحدة تعني نقيض طويل.'):
        tick=perf_counter()
        reply=model(question)
        if not reply:
            raise RuntimeError('Empty answer on full-model deployment smoke')
        replies.append({'question':question,'answer':reply,'seconds':perf_counter()-tick})
    payload={'device':model.torch.cuda.get_device_name(), 'config':model.model.config.model_type,
             'parameters':sum(x.numel() for x in model.model.parameters()),'load_seconds':loaded,
             'peak_bytes':model.torch.cuda.max_memory_allocated(), 'replies':replies}
    with a.output.open('x') as file:
        json.dump(payload,file,ensure_ascii=False,indent=2)


if __name__=='__main__':
    main()
