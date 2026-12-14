import json
from pathlib import Path
from hashlib import file_digest
from huggingface_hub import snapshot_download
ROOT=Path(__file__).resolve().parents[1]
mapping=json.loads((ROOT/'configs/reference-revisions.json').read_text())
result={}
for name,entry in mapping.items():
    repo='mlx-community/'+name
    destination=ROOT/'runtime/restoration-models'/name
    resolved=Path(snapshot_download(repo,revision=entry['revision'],token=False,
         local_dir=destination,allow_patterns=['*.safetensors','*.json','*.jinja','*.txt','*.model','LICENSE','README.md'],max_workers=2))
    for file,digest in entry['shard_sha256'].items():
        with (resolved/file).open('rb') as f:
            assert file_digest(f,'sha256').hexdigest()==digest,file
    result[name]={'path':str(resolved),'revision':entry['revision'],'shards_sha256':entry['shard_sha256']}
    print('Restored comparison model',name,entry['revision'],flush=True)
