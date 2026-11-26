import json
from revolution_x.research import read_jsonl


def test_jsonl_unicode_line_separators_are_string_data_not_records(tmp_path):
    rows=[{'text':'سطر\u2028داخل\u2029النص\u0085نفسه'},{'text':'real\nnew line is escaped'}]
    path=tmp_path/'data.jsonl'
    path.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows),encoding='utf-8')
    assert read_jsonl(path)==rows
