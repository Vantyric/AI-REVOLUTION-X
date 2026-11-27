"""Check every pre-v0.9 inventoried artifact and all cached foundation shards."""
import json
from pathlib import Path
import subprocess
from revolution_x.research import file_sha256,write_json
before=json.loads(Path('runtime/v09/preflight.json').read_text())
missing=[];changed=[]
for name,entry in before['files'].items():
    path=Path(name)
    if not path.is_file():missing.append(name)
    elif file_sha256(path)!=entry['sha256']:changed.append(name)
base=Path(json.loads(Path('runtime/v08/paths.json').read_text())['base'])/'model.safetensors'
models=[{'model':'Qwen3-4B','file':base.name,'sha256':file_sha256(base),
    'expected':'2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f'}]
for model,entry in json.loads(Path('runtime/v07-model-snapshots.json').read_text()).items():
    for name,digest in entry['shard_sha256'].items():
        models.append({'model':model,'file':name,'sha256':file_sha256(Path(entry['path'])/name),'expected':digest})
tags={name:subprocess.check_output(['git','rev-parse',name],text=True).strip() for name in ('safety/pre-v09-caf7fee','research/v08-package-20261126','bdeb0ca')}
passed=not missing and not changed and all(r['sha256']==r['expected'] for r in models)
assert tags['safety/pre-v09-caf7fee']==before['starting_commit']
write_json('reports/v09/preservation-verification.json',{'passed':passed,'inventoried_files':len(before['files']),
    'missing':missing,'changed':changed,'foundation_shards':models,'recovery_commits':tags})
print('Preserved',len(before['files']),'artifacts; base shards:',len(models),'passed:',passed,flush=True)
if not passed:raise RuntimeError('Preservation check failed')
