"""Create private local review archives; no upload or automatic model promotion."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile
from revolution_x.research import file_sha256,write_json,read_jsonl
from rx_v08_export import SOURCE_PATHS,validate_source
from rx_v09_registry import portable

PREFIX='AI-REVOLUTION-X/'
SOURCE_PATHS=SOURCE_PATHS+['ARCHITECTURE.md','RESEARCH_REPORT.md']

def add(archive,name,content):
    if Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError('Unsafe archive path')
    member=tarfile.TarInfo(PREFIX+name);member.size=len(content);member.mode=0o644
    archive.addfile(member,io.BytesIO(content))

def payload(path):
    raw=path.read_bytes()
    if path.suffix in ('.json','.jsonl'):
        value=read_jsonl(path) if path.suffix=='.jsonl' else json.loads(raw)
        changed=portable(value)
        if changed!=value:
            return (''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in changed) if path.suffix=='.jsonl'
                else json.dumps(changed,ensure_ascii=False,indent=2)+'\n').encode()
    if path.suffix in ('.log','.txt','.md'):
        return portable(raw.decode()).encode()
    return raw

def record(path,content):
    original=file_sha256(path);exported=hashlib.sha256(content).hexdigest()
    return {'path':str(path),'original_sha256':original,'portable_sha256':exported,'bytes':len(content),'byte_identical':original==exported}

def weights(output):
    paths=[]
    for run in Path('runtime/adapters').glob('v09-*'):
        paths+=list(run.glob('*.safetensors'))+list(run.glob('*.state.json'))
        paths += [run/name for name in ('adapter_config.json','run-config.json','initial-adapter-sha256.json') if (run/name).is_file()]
    run=Path('runtime/adapters/qwen3-4b-v09-entry-smoke')
    paths+=list(run.glob('*.safetensors'))+list(run.glob('*.json'))
    paths+=list((run/'checked-run').glob('*.safetensors'))+list((run/'checked-run').glob('*.state.json'))
    paths+=[run/'checked-run/adapter_config.json',run/'checked-run/run-config.json']
    paths+=list(Path('runtime/v09/scratch').glob('*.pt'))+list(Path('runtime/v09/scratch-scale').glob('*.pt'))
    paths+=list(Path('runtime/v09/peft-format-smoke').glob('*'))
    rows=[]
    with tarfile.open(output,'x:gz') as archive:
        for path in sorted(set(p for p in paths if p.is_file())):
            content=payload(path);add(archive,str(path),content)
            entry=record(path,content)
            entry['kind']=('scratch-state' if path.suffix=='.pt' else 'optimizer' if '.optimizer.' in path.name
                else 'rng' if '.random.' in path.name else 'model-tensors' if path.suffix=='.safetensors' else 'metadata')
            entry['license']='MIT' if 'scratch' in str(path) else 'Apache-2.0 adapter; code metadata MIT'
            rows.append(entry)
        add(archive,'weights-v09/LICENSE-QWEN-APACHE-2.0',Path('deploy/huggingface-model/LICENSE').read_bytes())
        add(archive,'weights-v09/LICENSE-SCRATCH-MIT',Path('LICENSE').read_bytes())
        add(archive,'weights-v09/MODEL_CARD.md',Path('MODEL_CARD.md').read_bytes())
        add(archive,'weights-v09/THIRD_PARTY_NOTICES.md',Path('THIRD_PARTY_NOTICES.md').read_bytes())
        add(archive,'weights-v09/README.md',b'''# v0.9 research weights and resume states

All Qwen adapters are experimental and unapproved. Base model weights are not
included; provision the pinned licensed base in the measured report. Scratch is
independent synthetic addition training under MIT, not a general chat model.
Model, optimizer and RNG tensors have byte-identical digests in the manifest.
Metadata has operator paths redacted. Original immutable local states remain
in the owner's repository. External resume needs an audited path migration:
verify tensors, base revision/shards, source and dataset hashes; point model/data
fields in a copied state at the provisioned local snapshots and retain an audit
of the old/new configuration hashes. Never bypass source/data/tensor checks.
The ordinary serving loader cannot approve these research artifacts.
A PEFT format smoke export is included separately; exact floating/quantized
behavior equivalence and full Linux/CUDA acceptance have not been demonstrated.
''')
        add(archive,'weights-v09/manifest.json',(json.dumps({'files':rows,'promoted':False,'base_weights_included':False},indent=2)+'\n').encode())
    return rows

def evidence(output):
    paths=list(Path('reports/v09').glob('*.json'))+list(Path('reports/v09').glob('*.jsonl'))
    paths+=list(Path('reports').glob('qwen3-4b-v09-entry-smoke-*.json'))
    for directory in ('data-v2','context-data-v2','reasoning-data','sign-balanced-data'):
        paths += [p for p in Path('runtime/v09',directory).glob('*') if p.suffix in ('.json','.jsonl') and p.name not in ('confirmation.json','final_locked.json')]
    for filename in ('development-pilot.json','replay-qualification.json','replay.jsonl','public-suite.json','precision-cases.json','preflight.json'):
        paths.append(Path('runtime/v09',filename))
    paths+=list(Path('runtime/v09/public-corpora').glob('*'))
    paths+=list(Path('runtime/v09/scratch').glob('*.json'))+list(Path('runtime/v09/scratch-scale').glob('*.json'))
    paths+=list(Path('runtime/v09').glob('wheel-*.log'))
    for run in Path('runtime/adapters').glob('v09-*'):
        paths+=list(run.glob('experiment-through-*.json'))+list(run.glob('events.jsonl'))+list(run.glob('run-config.json'))
    paths+=list(Path('runtime/adapters/qwen3-4b-v09-entry-smoke/checked-run').glob('experiment-through-*.json'))
    paths+=list(Path('runtime/adapters/qwen3-4b-v09-entry-smoke/checked-run').glob('events.jsonl'))
    # Exposed v0.8 retention baseline and exact input preserve the comparison.
    paths += [Path('reports/v08/base-development.json'),Path('runtime/v08/data-v3/development.json'),
        Path('runtime/v08/data-v3/train.json'),Path('runtime/v07-corpora/gsm8k-train.jsonl')]
    rows=[];commits=set()
    for path in paths:
        if path.suffix=='.json':
            value=json.loads(path.read_text())
            if isinstance(value,dict):
                for key in ('git_commit','git_commit_at_start','source_commit'):
                    if value.get(key):commits.add(value[key])
    snapshots=[]
    with tarfile.open(output,'x:gz') as archive:
        for path in sorted(set(p for p in paths if p.is_file())):
            if path.name=='final_locked.json' or ('data-v2' in path.parts and path.name=='confirmation.json'):
                raise ValueError('Sealed language-model split must not be exported')
            content=payload(path);add(archive,str(path),content);rows.append(record(path,content))
        # Exact historical source is retained for report-level source fingerprints.
        for commit in sorted(commits):
            if not re.fullmatch('[0-9a-f]{40}',commit):raise ValueError('Invalid source commit')
            content=subprocess.check_output(['git','archive','--format=tar.gz',commit,'--','src/revolution_x','scripts','configs','pyproject.toml'])
            name=f'reproduction-sources/{commit}.tar.gz'
            # Source archives exclude the data, reports and personal caches.
            with tarfile.open(fileobj=io.BytesIO(content)) as inner:
                for member in inner:
                    if member.isfile():
                        raw=inner.extractfile(member).read()
                        if re.search(rb'/(?:Users|home)/[A-Za-z0-9._-]+/',raw):raise ValueError('Private path in historical source')
            add(archive,name,content);snapshots.append({'path':name,'commit':commit,'sha256':hashlib.sha256(content).hexdigest()})
        add(archive,'evidence-v09/manifest.json',(json.dumps({'files':rows,'historical_source_snapshots':snapshots,
            'redaction':'Operator paths replaced; data/predictions/scores unchanged unless noted by digest.',
            'sealed_lm_splits_included':False,'scratch_confirmation_consumed':True,'published':False},indent=2)+'\n').encode())
        add(archive,'evidence-v09/THIRD_PARTY_NOTICES.md',Path('THIRD_PARTY_NOTICES.md').read_bytes())
        add(archive,'evidence-v09/LICENSE-MIT',Path('LICENSE').read_bytes())
    return rows,snapshots

def verify(archive_path,rows):
    with tarfile.open(archive_path) as archive:
        for row in rows:
            content=archive.extractfile(PREFIX+row['path']).read()
            if hashlib.sha256(content).hexdigest()!=row['portable_sha256']:raise ValueError('Archive content mismatch')
            if row['path'].endswith(('.pt','.safetensors')) and not row['byte_identical']:
                raise ValueError('Tensor bytes must not be modified')

def main(output):
    output.mkdir(parents=True,exist_ok=False)
    source=output/'AI-REVOLUTION-X-v0.9-source-review.tar.gz'
    model=output/'AI-REVOLUTION-X-v0.9-weights-review.tar.gz'
    proof=output/'AI-REVOLUTION-X-v0.9-evidence-review.tar.gz'
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    subprocess.run(['git','archive','--format=tar.gz','--prefix='+PREFIX,'--output='+str(source),'HEAD','--',*SOURCE_PATHS],check=True)
    count=validate_source(source)
    weight_rows=weights(model);verify(model,weight_rows)
    proof_rows,snapshots=evidence(proof);verify(proof,proof_rows)
    validate_source(proof,allow_research_runtime=True)
    wheel=Path('runtime/v09/wheel/ai_revolution_x-0.9.0-py3-none-any.whl')
    with (output/wheel.name).open('xb') as file:file.write(wheel.read_bytes())
    write_json(output/'review-archives.json',{'source_commit':commit,'source_entries':count,
        'archives':{p.name:{'sha256':file_sha256(p),'bytes':p.stat().st_size} for p in (source,model,proof,output/wheel.name)},
        'weight_files':len(weight_rows),'model_tensor_files':sum(r['kind']=='model-tensors' for r in weight_rows),
        'scratch_states':sum(r['kind']=='scratch-state' for r in weight_rows),'evidence_files':len(proof_rows),
        'historical_source_snapshots':len(snapshots),'base_weights_included':False,'promoted':False,'published':False})
    print('Verified local v0.9 archives',len(weight_rows),'weight/state/metadata files,',len(proof_rows),'evidence files',flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output)
