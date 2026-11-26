from hashlib import sha256
import json
from pathlib import Path

import pytest
from revolution_x.approved_adapter import model_fingerprint, verified_adapter
from revolution_x.serving import load_backend


def release(tmp_path):
    base = tmp_path/'base'
    base.mkdir()
    for name in ('config.json','tokenizer.json','tokenizer_config.json','model.safetensors'):
        (base/name).write_bytes(name.encode())
    config = b'{"fine_tune_type":"lora"}'
    weights = b'fixture'
    proof = json.dumps({'passes_confirm':True,'scope':'chat',
                        'checkpoint_sha256':sha256(weights).hexdigest()}).encode()
    (tmp_path/'approval-report.json').write_bytes(proof)
    record = {'schema':1, 'approval':'chat','backend':'mlx','base_sha256':model_fingerprint(base),
              'evaluation':{'passed':True,'report_sha256':sha256(proof).hexdigest()},
              'files':{'adapter_config.json':sha256(config).hexdigest(),
                       'adapters.safetensors':sha256(weights).hexdigest()}}
    (tmp_path/'adapter_config.json').write_bytes(config)
    (tmp_path/'adapters.safetensors').write_bytes(weights)
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps(record))
    return manifest, base, record


def test_stages_verified_bytes_and_refuses_modified_weights(tmp_path):
    manifest, base, _ = release(tmp_path)
    with verified_adapter(manifest,base) as staging:
        path=Path(staging)
        assert (path/'adapters.safetensors').read_bytes()==b'fixture'
        (tmp_path/'adapters.safetensors').write_bytes(b'changed')
        assert (path/'adapters.safetensors').read_bytes()==b'fixture'
    assert not path.exists()
    with pytest.raises(ValueError,match='fingerprint mismatch'):
        with verified_adapter(manifest,base):
            pytest.fail('Changed weights were accepted')


def test_refuses_cross_backend_rejected_or_wrong_base(tmp_path):
    manifest, base, record=release(tmp_path)
    with pytest.raises(ValueError,match='MLX'):
        load_backend('transformers',base,64,manifest)
    record['evaluation']['passed']=False
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError,match='evaluation'):
        with verified_adapter(manifest,base):
            pytest.fail('Failed adapter accepted')
    record['evaluation']['passed']=True
    manifest.write_text(json.dumps(record))
    (base/'model.safetensors').write_bytes(b'new base')
    with pytest.raises(ValueError,match='snapshot'):
        with verified_adapter(manifest,base):
            pytest.fail('Mismatched base accepted')


def test_rejects_modified_or_route_only_evidence(tmp_path):
    manifest, base, _ = release(tmp_path)
    proof = tmp_path/'approval-report.json'
    proof.write_text('{"passes_confirm":true,"scope":"route"}')
    with pytest.raises(ValueError,match='Evaluation report fingerprint'):
        with verified_adapter(manifest,base):
            pytest.fail('Modified evaluation accepted')
    record = json.loads(manifest.read_text())
    record['evaluation']['report_sha256']=sha256(proof.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError,match='did not approve'):
        with verified_adapter(manifest,base):
            pytest.fail('Route-only evidence accepted for chat')
