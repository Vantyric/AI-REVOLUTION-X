"""Prepared external-host acceptance; never silently falls back from CUDA."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')


def main(args):
    import torch
    if not torch.cuda.is_available():raise RuntimeError('An external CUDA host is required; CPU fallback is disabled')
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from peft import PeftModel
    from revolution_x.research import write_json,file_sha256
    if args.output.exists():raise FileExistsError(args.output)
    if torch.cuda.mem_get_info()[0]<10*2**30:raise RuntimeError('Require 10 GiB free CUDA memory for this acceptance recipe')
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,trust_remote_code=False,
        use_safetensors=True,dtype='auto').to('cuda').eval()
    if args.adapter:model=PeftModel.from_pretrained(model,args.adapter,local_files_only=True).eval()
    rows=json.loads(args.data.read_text());results=[]
    for row in rows:
        ids=tok.apply_chat_template(row['messages'],tokenize=True,return_dict=False,
            add_generation_prompt=True,enable_thinking=False,return_tensors='pt').to('cuda')
        if ids.shape[-1]>2048:raise ValueError('Input context bound')
        torch.cuda.synchronize();tick=perf_counter()
        with torch.inference_mode():output=model.generate(ids,max_new_tokens=1024,do_sample=False)
        torch.cuda.synchronize()
        results.append({'id':row['id'],'prediction':tok.decode(output[0,ids.shape[-1]:],skip_special_tokens=True),
            'seconds':perf_counter()-tick,'emitted_tokens':output.shape[-1]-ids.shape[-1]})
    write_json(args.output,{'dataset_sha256':file_sha256(args.data),'results':results,
        'max_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'device':torch.cuda.get_device_name(),
        'limits':'Generation capture only. Grade with the same declared protocol and compare to a matching upstream-base run. No automatic deployment.'})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for flag in ('model','data','output'):p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--adapter',type=Path)
    main(p.parse_args())
