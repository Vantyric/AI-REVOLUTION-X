"""Verify an operator-installed local release manifest before enabling an MLX adapter."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

ARTIFACTS = ('adapter_config.json', 'adapters.safetensors')
SHA256 = re.compile(r'[0-9a-f]{64}')


def digest(path):
    with path.open('rb') as file:
        from hashlib import file_digest
        return file_digest(file, 'sha256').hexdigest()


def model_fingerprint(model_dir):
    root = Path(model_dir)
    shards = sorted(root.glob('model*.safetensors'))
    if not shards:
        raise ValueError('Model snapshot has no safetensors shards')
    components = ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja']
    paths = shards + [root/name for name in components if (root/name).is_file()]
    if not all((root/name).is_file() for name in components[:3]):
        raise ValueError('Model snapshot is incomplete')
    payload = {path.name: digest(path) for path in paths}
    return sha256(json.dumps(payload, sort_keys=True, separators=(',',':')).encode()).hexdigest()


@contextmanager
def verified_adapter(manifest_path, model_dir):
    """Stage exactly the checked bytes, avoiding a reopen race on the adapter source."""
    manifest = Path(manifest_path).resolve(strict=True)
    if manifest.stat().st_size > 32768:
        raise ValueError('Adapter manifest is too large')
    record = json.loads(manifest.read_text())
    if record.get('schema') != 1 or record.get('approval') != 'chat' or record.get('backend') != 'mlx':
        raise ValueError('Manifest must approve an MLX adapter for chat')
    recorded_files = record.get('files')
    if not isinstance(recorded_files, dict) or set(recorded_files) != set(ARTIFACTS):
        raise ValueError('Unexpected adapter release files')
    evidence = record.get('evaluation')
    if not isinstance(evidence, dict) or evidence.get('passed') is not True:
        raise ValueError('An accepted evaluation is required')
    if not SHA256.fullmatch(str(evidence.get('report_sha256',''))):
        raise ValueError('Missing evaluation fingerprint')
    proof = manifest.parent / 'approval-report.json'
    if proof.is_symlink() or not proof.is_file() or proof.stat().st_size > 2**20:
        raise ValueError('Missing or invalid evaluation report')
    proof_bytes = proof.read_bytes()
    if sha256(proof_bytes).hexdigest() != evidence['report_sha256']:
        raise ValueError('Evaluation report fingerprint mismatch')
    result = json.loads(proof_bytes)
    if (result.get('passes_confirm') is not True or result.get('scope') != 'chat'
            or result.get('checkpoint_sha256') != recorded_files['adapters.safetensors']):
        raise ValueError('Evaluation did not approve these chat weights')
    if record.get('base_sha256') != model_fingerprint(model_dir):
        raise ValueError('Adapter manifest does not match model snapshot')
    with TemporaryDirectory(prefix='rx-approved-adapter-') as staged:
        for name, limit in [('adapter_config.json', 32768), ('adapters.safetensors', 128 * 2**20)]:
            source = manifest.parent / name
            if source.is_symlink() or not source.is_file():
                raise ValueError(f'Invalid release file {name}')
            with source.open('rb') as file:
                content = file.read(limit+1)
            if not content or len(content)>limit or sha256(content).hexdigest()!=recorded_files[name]:
                raise ValueError(f'Adapter release fingerprint mismatch for {name}')
            if name == 'adapter_config.json':
                config = json.loads(content)
                if config.get('fine_tune_type') not in {'lora','dora'}:
                    raise ValueError('Unsupported approved adapter type')
            (Path(staged)/name).write_bytes(content)
        yield staged
