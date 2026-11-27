"""Post-selection formatting diagnostics; never used for acceptance or score repair."""
import json
from pathlib import Path
import re
from revolution_x.research import file_sha256,write_json
from rx_v09_public_code import score

def main():
    selection=Path('reports/v09/selection.json')
    assert selection.exists(),'Freeze selection before this diagnostic'
    tasks={r['id']:r for r in json.loads(Path('runtime/v09/development-pilot.json').read_text())}
    summaries=[]
    for path in sorted(Path('reports/v09').glob('*-development.json')):
        data=json.loads(path.read_text())
        if not data.get('checkpoint_sha256'):continue
        recoveries=[]
        for item in data['items']:
            if item['correct']:continue
            row=tasks[item['id']];text=item['prediction'].strip()
            if row.get('scorer')=='code':
                fences=re.findall(r'```(?:python|py)?\s*\n?(.*?)```',text,re.S)
                candidate=fences[0] if len(fences)==1 else re.split(r'(?im)^\s*Final\s*:',text)[0].strip()
                if candidate!=text and score(candidate,row['answer'],row['tests']):
                    recoveries.append({'id':row['id'],'domain':row['domain'],'kind':'supported_function_passes_after_wrapper_removal'})
            elif row.get('scorer')=='json':
                candidate=re.sub(r'^```(?:json)?\s*|\s*```$','',text)
                try:
                    obj=json.loads(candidate)
                    exact=json.dumps(obj,sort_keys=True,allow_nan=False)==json.dumps(row['answer'],sort_keys=True,allow_nan=False)
                except (ValueError,TypeError):exact=False
                if candidate!=text and exact:recoveries.append({'id':row['id'],'domain':row['domain'],'kind':'typed_json_matches_after_fence_removal'})
        summaries.append({'report':str(path),'strict_correct':sum(r['correct'] for r in data['items']),
            'n':len(data['items']),'verified_wrapper_recoveries':recoveries})
    write_json('reports/v09/posthoc-format-audit.json',{'selection_sha256':file_sha256(selection),'used_for_selection':False,
        'runs':summaries,'scope':'Only explicit code/JSON wrapper removal. Supported code assertions plus OS sandbox; not a general content rubric. Primary scores and rejection decisions remain unchanged.'})
    print([(Path(r['report']).stem,len(r['verified_wrapper_recoveries'])) for r in summaries],flush=True)
if __name__=='__main__':main()
