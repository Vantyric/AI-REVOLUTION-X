"""Hold the shared GPU lock around the legacy-compatible two-run comparison."""
import fcntl
import json
from pathlib import Path
import subprocess
from revolution_x.research import write_json,file_sha256
with Path('runtime/v08/metal.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    subprocess.run(['bash','scripts/eval_adapter.sh','runtime/adapters/qwen3-4b-v09-entry-smoke'],check=True)
reports={label:Path(f'reports/qwen3-4b-v09-entry-smoke-{label}.json') for label in ('base','tuned')}
write_json('reports/v09/entry-smoke.json',{'update_count':2,'evidence':{name:{'sha256':file_sha256(path),'report':json.loads(path.read_text())} for name,path in reports.items()},
    'scope':'Normal launcher and artifact integration only; eight easy QA requests cannot approve weights.','promoted':False})
