"""Offline unit tests for the controlled dataset pilot."""
import importlib.util
import json
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('rxv03',Path(__file__).parents[1]/'scripts/rx_v03_prepare.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

EXAMPLES = [
 ('What is 3 + 4?', '7'),
 ('Compute 9 - 3.', '6'),
 ('What is 8 * 4?', '32'),
 ('Compute 24 / 3. Give an integer.', '8'),
 ('Solve for x: x + 2 = 7. Give x only.', '5'),
 ('In Python, what is the output of print(sum([2, 5, 2]))?', '9'),
 ('Is 9 greater than 3? Answer yes or no.', 'yes'),
 ('احسب 7 + 9 وأجب بالعدد فقط.', '16'),
]

def row(q,ans):
 return {'messages':[{'role':'system','content':'system'},
                     {'role':'user','content':q+m.SUFFIX},
                     {'role':'assistant','content':ans}]}

@pytest.mark.parametrize('q,answer',EXAMPLES)
def test_worked_verifiable(q,answer):
    prompt, completion=m.worked(q+m.SUFFIX, answer)
    assert answer in completion
    assert 'only the final answer, no explanation' not in prompt


def test_bad_input_rejected():
    with pytest.raises(ValueError):m.worked('What is 3 + 4?'+m.SUFFIX,'700')
    with pytest.raises(ValueError):m.worked('What is the capital of France?'+m.SUFFIX,'Paris')


def test_data_creation_idempotent_without_rewriting(tmp_path):
    source=tmp_path/'source';source.mkdir()
    for split in ['train','valid','test']:
        r=[row(q,answer) for q,answer in EXAMPLES]
        (source/f'{split}.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in r))
    dest=tmp_path/'out'
    first=m.create(source,dest)
    assert first['rich_examples']==4
    first_bytes=(dest/'train.jsonl').read_bytes()
    again=m.create(source,dest)
    assert again==first
    assert first_bytes==(dest/'train.jsonl').read_bytes()
    assert (dest/'valid.jsonl').read_bytes()==(source/'valid.jsonl').read_bytes()
    assert (dest/'test.jsonl').read_bytes()==(source/'test.jsonl').read_bytes()
    val=json.loads((dest/'valid_qa.json').read_text())
    assert len(val)==8
    assert not val[0]['question'].endswith(m.SUFFIX)
    (dest/'train.jsonl').write_text('different')
    with pytest.raises(FileExistsError):m.create(source,dest)
