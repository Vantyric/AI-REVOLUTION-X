"""Keep the familiar training launcher on the audited assistant-only SFT path."""
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from revolution_x.research import file_sha256,write_json


def prepare(source,destination):
    destination.mkdir(parents=True,exist_ok=False)
    counts={}
    for name in ('train','valid'):
        path=source/(name+'.jsonl')
        rows=[json.loads(line) for line in path.read_text().splitlines() if line]
        if not rows:raise ValueError('Nonempty training and validation splits required')
        with (destination/(name+'.jsonl')).open('x') as output:
            for index,row in enumerate(rows):
                messages=row['messages']
                roles=[message['role'] for message in messages]
                if roles==['user','assistant']:
                    messages=[{'role':'system','content':"Follow the user's instructions."},*messages]
                elif roles!=['system','user','assistant']:
                    raise ValueError('Only single-turn chat records are supported')
                output.write(json.dumps({'id':f'{name}-{index}','domain':'legacy-sft','difficulty':1,
                    'messages':messages},ensure_ascii=False)+'\n')
        counts[name]=len(rows)
    write_json(destination/'manifest.json',{'source_sha256':{name:file_sha256(source/(name+'.jsonl')) for name in ('train','valid')},
        'counts':counts,'change':'Insert a trusted system turn when absent and retain every user/assistant text unchanged.'})
    return counts


def main():
    from huggingface_hub import try_to_load_from_cache,snapshot_download
    identifier=os.getenv('RX_RUN_ID')
    if identifier is None:
        from datetime import datetime,timezone
        identifier=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    if not re.fullmatch(r'[A-Za-z0-9._-]+',identifier):raise ValueError('Invalid RX_RUN_ID')
    iterations=int(os.getenv('RX_LORA_ITERS','60'))
    if not 1<=iterations<=200:raise ValueError('The local pilot supports 1 through 200 updates')
    source=Path(os.getenv('RX_LORA_DATA','data/lora_demo'))
    model_id=os.getenv('RX_MODEL','mlx-community/Qwen3-4B-Instruct-2507-4bit')
    if Path(model_id).is_dir():
        model=Path(model_id).resolve()
    else:
        cached=try_to_load_from_cache(model_id,'config.json')
        model=Path(cached).parent if isinstance(cached,str) else None
        if model is None or not (model/'model.safetensors.index.json').is_file():
            model=Path(snapshot_download(model_id,allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja']))
        index=json.loads((model/'model.safetensors.index.json').read_text())
        if not all((model/name).is_file() for name in set(index['weight_map'].values())):
            model=Path(snapshot_download(model_id,allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja']))
    output=Path('runtime/adapters')/('qwen3-4b-'+identifier)
    output.mkdir(parents=True,exist_ok=False)
    normalized=output/'normalized-data'
    counts=prepare(source,normalized)
    command=[sys.executable,'-u','scripts/rx_v08_train.py','--model',str(model),'--data',str(normalized),
        '--output',str(output/'checked-run'),'--updates',str(iterations),'--accumulate','1',
        '--save-every',str(min(20,iterations))]
    write_json(output/'run-start.json',{'command':command,'source_data':str(source),'counts':counts,'status':'starting'})
    subprocess.run(command,check=True)
    trained=output/'checked-run'/f'step-{iterations:06}.safetensors'
    for source_file,name in ((trained,'adapters.safetensors'),(output/'checked-run/adapter_config.json','adapter_config.json')):
        with source_file.open('rb') as incoming,(output/name).open('xb') as outgoing:
            shutil.copyfileobj(incoming,outgoing)
    write_json(output/'run_meta.json',{'model':model_id,'data':str(source),'run_id':identifier,
        'status':'adapter_file_created_not_yet_evaluated','checkpoint_sha256':file_sha256(output/'adapters.safetensors'),
        'audited_run':str(output/'checked-run'),'promoted':False})
    print('Adapter produced for evaluation',output,flush=True)


if __name__=='__main__':main()
