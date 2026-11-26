import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rx_v09_compat_train import prepare
from revolution_x.research import read_jsonl


def test_normal_training_entry_retains_unicode_separators_and_original_files(tmp_path):
    source=tmp_path/'source';source.mkdir()
    messages=[{'role':'user','content':'first\u2028second'},{'role':'assistant','content':'one\u0085two\u2029three'}]
    raw=json.dumps({'messages':messages},ensure_ascii=False)+'\n'
    for name in ('train','valid'):(source/(name+'.jsonl')).write_text(raw)
    prepare(source,tmp_path/'prepared')
    for name in ('train','valid'):
        assert (source/(name+'.jsonl')).read_text()==raw
        assert read_jsonl(tmp_path/'prepared'/(name+'.jsonl'))[0]['messages'][1:]==messages
