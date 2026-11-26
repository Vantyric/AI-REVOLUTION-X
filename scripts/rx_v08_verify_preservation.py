"""Verify the pre-v0.8 inventory and all provisioned foundation weight bytes."""
import json
from pathlib import Path
import subprocess
from revolution_x.research import file_sha256, write_json


def main():
    before=json.loads(Path('runtime/v08/preflight-private.json').read_text())
    changed_by_git=set(subprocess.check_output(
        ['git','diff','--name-only','safety/pre-v08-8dbc90c','HEAD'],text=True).splitlines())
    changed=[];missing=[];unexpected=[];unchanged=0;protected=0
    for name,entry in before['files'].items():
        path=Path(name)
        if not path.is_file():missing.append(name);continue
        different=file_sha256(path)!=entry['sha256']
        if different:
            changed.append(name)
            if name.startswith(('runtime/','data/','reports/','artifacts/')):
                unexpected.append(name)
            elif name not in changed_by_git and not name.startswith('src/ai_revolution_x.egg-info/'):
                unexpected.append(name)
        else:
            unchanged+=1
            if name.startswith(('runtime/','data/','reports/','artifacts/')):protected+=1
    models=[]
    mapping=json.loads(Path('runtime/v08/paths.json').read_text())
    base=Path(mapping['base'])/'model.safetensors'
    base_hash=file_sha256(base)
    expected='2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f'
    models.append({'model':'Qwen3-4B-Instruct-2507-4bit','file':base.name,'sha256':base_hash,'unchanged':base_hash==expected})
    for model,entry in json.loads(Path('runtime/v07-model-snapshots.json').read_text()).items():
        for filename,digest in entry['shard_sha256'].items():
            actual=file_sha256(Path(entry['path'])/filename)
            models.append({'model':model,'file':filename,'sha256':actual,'unchanged':actual==digest})
    rollback=subprocess.check_output(['git','rev-parse','safety/pre-v08-8dbc90c'],text=True).strip()
    older=subprocess.check_output(['git','rev-parse','bdeb0ca'],text=True).strip()
    passed=not missing and not unexpected and all(row['unchanged'] for row in models)
    assert rollback=='8dbc90c8f3e925f069f2168af09b2a2e788c4a11'
    report={'passed':passed,'inventory_files':len(before['files']),'unchanged_files':unchanged,
        'unchanged_protected_runtime_data_reports_artifacts':protected,
        'intentional_source_or_generated_metadata_changes':changed,'missing':missing,'unexpected_changes':unexpected,
        'foundation_weight_shards':models,'rollback_commit':rollback,'older_rollback_commit':older,
        'limits':'Generated package metadata is regenerable. Historical code versions remain in Git; no previous runtime, dataset or report changed.'}
    write_json('reports/v08/preservation-verification-final.json',report)
    print({key:report[key] for key in ('passed','inventory_files','unchanged_files','unchanged_protected_runtime_data_reports_artifacts','missing','unexpected_changes')},flush=True)
    if not passed:raise RuntimeError('Preservation check failed')


if __name__=='__main__':main()
