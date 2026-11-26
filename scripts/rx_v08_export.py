"""Create local source and experimental-adapter review archives without publishing."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile

from revolution_x.research import file_sha256,write_json
from rx_v08_registry import portable

SOURCE_PATHS=[
    'LICENSE','README.md','README_AR.md','THIRD_PARTY_NOTICES.md','CONTRIBUTING.md',
    'CODE_OF_CONDUCT.md','SECURITY.md','CHANGELOG.md','ROADMAP.md','MODEL_CARD.md',
    'DATASET_CARD.md','RESEARCH.md','BENCHMARKS.md','REPRODUCIBILITY.md','LIMITATIONS.md',
    'INSTALLATION.md','CITATION.cff','pyproject.toml','.dockerignore','.github',
    'src','deploy','docs','configs','data','scripts','tests','requirements',
]


def append_bytes(archive,name,payload):
    info=tarfile.TarInfo('AI-REVOLUTION-X-adapters/'+name)
    info.size=len(payload);info.mode=0o644
    archive.addfile(info,io.BytesIO(payload))


def archive_adapters(output):
    evaluated={}
    for report in Path('reports/v08').glob('*-development.json'):
        data=json.loads(report.read_text())
        if data.get('checkpoint_sha256'):evaluated[data['checkpoint_sha256']]=report
    records=[]
    with tarfile.open(output,'x:gz') as archive:
        for source,destination in [('MODEL_CARD.md','README.md'),('deploy/huggingface-model/LICENSE','LICENSE'),
                                   ('THIRD_PARTY_NOTICES.md','THIRD_PARTY_NOTICES.md')]:
            append_bytes(archive,destination,Path(source).read_bytes())
        for run in sorted(Path('runtime/adapters').glob('v08-*')):
            weights=list(run.glob('step-*.safetensors'))+list(run.glob('adapters.safetensors'))
            for weight in weights:
                if '.optimizer.' in weight.name or '.random.' in weight.name:continue
                digest=file_sha256(weight)
                if digest not in evaluated:continue
                checkpoint=weight.stem
                prefix=run.name+'/'+checkpoint
                config=json.loads((run/'adapter_config.json').read_text())
                config.update(model='mlx-community/Qwen3-4B-Instruct-2507-4bit',
                    base_model_revision='50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b',
                    promoted=False,scope='research')
                append_bytes(archive,prefix+'/adapters.safetensors',weight.read_bytes())
                append_bytes(archive,prefix+'/adapter_config.json',(json.dumps(config,indent=2)+'\n').encode())
                evaluation=json.loads(evaluated[digest].read_text())
                evidence={key:evaluation[key] for key in ('dataset_sha256','checkpoint_sha256','domains','model_revision','script_sha256')}
                append_bytes(archive,prefix+'/development-evidence.json',(json.dumps(portable(evidence),indent=2)+'\n').encode())
                records.append({'path':prefix+'/adapters.safetensors','sha256':digest,
                                'evaluation_sha256':file_sha256(evaluated[digest]),'license':'Apache-2.0','scope':'research'})
        append_bytes(archive,'manifest.json',(json.dumps({'artifacts':records,'promoted':False,
            'limitations':'Development evidence alone cannot approve general chat. Use the independent decision report.'},indent=2)+'\n').encode())
    return records


def validate_source(path):
    credentials=re.compile(rb'(?:sk-[A-Za-z0-9_-]{32,}|ghp_[A-Za-z0-9]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)')
    private_paths=re.compile(rb'/(?:Users|home)/[A-Za-z0-9._-]+/')
    count=0
    with tarfile.open(path) as archive:
        for member in archive:
            count+=1
            components=Path(member.name).parts
            if any(value in components for value in ('runtime','.venv','.git','__pycache__')):
                raise ValueError('Unexpected private directory in source archive')
            if member.name.endswith(('.pt','.safetensors','.sqlite3')):
                raise ValueError('Unexpected binary in source archive')
            if member.isfile():
                content=archive.extractfile(member).read()
                if private_paths.search(content) or credentials.search(content):
                    raise ValueError('Private path or credential pattern in '+member.name)
    return count


def main(output):
    output.mkdir(parents=True,exist_ok=True)
    source=output/'AI-REVOLUTION-X-v0.8-source-review.tar.gz'
    adapters=output/'AI-REVOLUTION-X-v0.8-adapters-review.tar.gz'
    if source.exists() or adapters.exists():raise FileExistsError('Choose a new review output directory')
    subprocess.run(['git','archive','--format=tar.gz','--prefix=AI-REVOLUTION-X/',
        '--output='+str(source),'HEAD','--',*SOURCE_PATHS],check=True)
    count=validate_source(source)
    records=archive_adapters(adapters)
    with tarfile.open(adapters) as archive:
        for record in records:
            content=archive.extractfile('AI-REVOLUTION-X-adapters/'+record['path']).read()
            import hashlib
            if hashlib.sha256(content).hexdigest()!=record['sha256']:raise ValueError('Exported weight mismatch')
    write_json(output/'review-archives.json',{'source_sha256':file_sha256(source),'source_entries':count,
        'adapters_sha256':file_sha256(adapters),'adapter_artifacts':len(records),
        'code_license':'MIT','adapter_license':'Apache-2.0','base_weights_included':False,'published':False})
    print('Verified local source entries',count,'and experimental adapter artifacts',len(records),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output)
