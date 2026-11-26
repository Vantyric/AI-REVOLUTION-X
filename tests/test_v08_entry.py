import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rx_v08_compat_train import prepare


def test_legacy_training_entry_preserves_original_text_and_adds_required_metadata(tmp_path):
    source=tmp_path/'source'
    source.mkdir()
    messages=[{'role':'user','content':'احسب ٣ + ٤'},{'role':'assistant','content':'7'}]
    raw=json.dumps({'messages':messages},ensure_ascii=False)+'\n'
    for split in ('train','valid'):(source/(split+'.jsonl')).write_text(raw)
    output=tmp_path/'normalized'
    prepare(source,output)
    for split in ('train','valid'):
        assert (source/(split+'.jsonl')).read_text()==raw
        row=json.loads((output/(split+'.jsonl')).read_text())
        assert row['messages'][1:]==messages
        assert row['messages'][0]['role']=='system'
        assert row['domain']=='legacy-sft'


def test_legacy_training_entry_refuses_unsupported_turn_sequences(tmp_path):
    source=tmp_path/'source'
    source.mkdir()
    row={'messages':[{'role':'user','content':'one'},{'role':'user','content':'two'}]}
    for split in ('train','valid'):(source/(split+'.jsonl')).write_text(json.dumps(row)+'\n')
    with pytest.raises(ValueError,match='single-turn'):prepare(source,tmp_path/'normalized')
