"""Add authored situation variation to training-only Iraqi examples; retain all inputs."""
import json
from pathlib import Path
import shutil
from transformers import AutoTokenizer
from revolution_x.research import file_sha256,write_json
from revolution_x.sft import encode_chat

SCENARIOS=[
 'كان الفريق يجهز الأدوات لصيانة طاولة في الورشة.',
 'كانت المجموعة ترتب الكتب لتوزيعها على مكتبة جديدة.',
 'كان المشاركون يوزعون أدوار اجتماع العمل القادم.',
 'كان زميلان يصلحان خطأ في برنامج لجدول المهام.',
 'كان الأصدقاء يختارون موعد حافلة للذهاب إلى المتحف.',
 'كان الجيران ينسقون سقاية النباتات في الحديقة.',
 'كان المحاسب وزميله يراجعان جدول المصروفات.',
 'كان المرشد يرتب جولة تعريفية داخل المعرض.'
]


def main():
    source=Path('runtime/v09/data-v2');output=Path('runtime/v09/context-data')
    output.mkdir(exist_ok=False)
    model=json.loads(Path('runtime/v08/paths.json').read_text())['base']
    tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True,trust_remote_code=False)
    rows=[];changed=0
    for line in (source/'train.jsonl').read_text().splitlines():
        item=json.loads(line)
        if item['domain']=='iraqi-comprehension':
            index=int(item['id'].rsplit('-',1)[-1])
            item['messages'][1]['content']=SCENARIOS[index%len(SCENARIOS)]+'\n'+item['messages'][1]['content']
            changed+=1
        encode_chat(tokenizer,item['messages']);rows.append(item)
    with (output/'train.jsonl').open('x') as file:
        for item in rows:file.write(json.dumps(item,ensure_ascii=False)+'\n')
    shutil.copy2(source/'valid.jsonl',output/'valid.jsonl')
    write_json(output/'manifest.json',{'source_manifest_sha256':file_sha256(source/'manifest.json'),
        'training_sha256':file_sha256(output/'train.jsonl'),'validation_sha256':file_sha256(output/'valid.jsonl'),
        'authored_context_scenarios':SCENARIOS,'modified_training_rows':changed,'training_rows':len(rows),
        'human_review':False,'held_out_payloads_modified':False})
    print('Context training rows:',len(rows),'Iraqi varied situations:',changed,flush=True)


if __name__=='__main__':main()
