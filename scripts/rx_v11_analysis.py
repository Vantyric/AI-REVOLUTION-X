"""Recount paired outcomes and check generation journals. No prompts exported."""
from pathlib import Path as P
import json,sys,re,statistics
from revolution_x.research import file_sha256,paired_comparison,read_jsonl,write_json
from rx_v09_eval import DIGITS

def measures(r):
    t=r['prediction'].strip().translate(DIGITS)
    patterns={'planning':r'\d\d:\d\d','logic':r'YES|NO','iraqi':r'عم|خال|عمة|خالة','direct':r'[A-Za-z]+','abstention':'UNKNOWN'}
    shape=bool(re.fullmatch(patterns.get(r['domain'],r'-?\d+'),t))
    flag=re.fullmatch(r'(?is)(?:.*\n)?\s*\**(?:final(?: answer)?|answer|الجواب|النتيجة)\s*[:：]\s*\**([^\n*]+?)\**[.!]?',t)
    content=(flag[1] if flag else t).strip().strip('*'+chr(96)).rstrip('.!')
    return {'strict':r['correct'],'format':shape,'content':content.casefold()==str(r['answer']).casefold()}

def summarize(work,name,ref,code=False):
    def read(f):
        result=json.loads((work/(f+'.json')).read_text())
        assert result['items']==read_jsonl(work/(f+'.progress.jsonl'))
        for d,s in result['domains'].items():
            rows=[r for r in result['items'] if r['domain']==d]
            assert len(rows)==s['n'] and sum(r['correct'] for r in rows)==s['correct']
        return result
    a,b=read(ref),read(name)
    assert len(b['items'])==(28 if code else 60)
    assert [(r['id'],r['question'],r['answer']) for r in a['items']]==[(r['id'],r['question'],r['answer']) for r in b['items']]
    out={k:v for k,v in b.items() if k!='items'}
    out['baseline']=ref
    out['changed_outputs']=sum(x['prediction']!=y['prediction'] for x,y in zip(a['items'],b['items']))
    out['tokens']=sum(r['emitted_tokens'] for r in b['items'])
    for metric in (['execution'] if code else ['strict','content','format']):
        def view(result):
            rows=[dict(r,correct=r['correct'] if code else measures(r)[metric]) for r in result['items']]
            # Same underlying questions verified above. System prompt can differ.
            return dict(dataset_sha256=a['dataset_sha256'],items=rows)
        left,right=view(a),view(b)
        out[metric]=paired_comparison(left,right,seed=1111)
        out[metric]['correct']=sum(r['correct'] for r in right['items'])
    return out

def train(work,arm):
    p=work/arm
    result=json.loads((p/'experiment-through-000040.json').read_text())
    result['config']['model']='~/'+str(P(result['config']['model']).relative_to(P.home()))
    events=read_jsonl(p/'events.jsonl')
    visits=json.loads((work/'data-1111/visits.json').read_text())
    assert [x['step'] for x in events]==list(range(1,41))
    assert len(set(r['id'] for r in visits))==80
    assert sum(r['seq'] for r in visits)==result['consumed_training_tokens']==events[-1]['tokens_consumed']
    assert file_sha256(work/'data-1111/train.jsonl')==result['config']['data_sha256']
    for name,sha in result['checkpoint_sha256'].items(): assert file_sha256(p/name)==sha
    result.update(supervised_tokens=sum(r['target'] for r in visits),visits=len(visits),
        loss_first=events[0]['loss'],loss_last=events[-1]['loss'],loss_mean=statistics.mean(x['loss'] for x in events),
        gradient_norm_median=statistics.median(x['gradient_norm'] for x in events),
        clipped_updates=sum(x['gradient_norm']>1 for x in events),journal=events)
    return result

if __name__=='__main__':
    work=P(sys.argv[1])
    arms=['all-1111','attention-1111']
    result={'runs':{arm:train(work,arm) for arm in arms},'evaluations':{}}
    for name in ['base']+[a+'-'+str(s) for a in arms for s in (20,40)]+['budget','deliberate']:
        v=summarize(work,name,'base')
        result['evaluations'][name]=v
        print(name,[v[m]['correct'] for m in ['strict','content','format']],v['budget_exhausted'],v['content']['grouped_ci95'])
    for arm in ['base']+arms:
        v=summarize(work,'code-'+arm,'code-base',True)
        result['evaluations']['code-'+arm]=v
        print(arm,v['execution']['correct'])
    marker=work/'marker'
    result['runs']['marker']=train(marker,'all-1111')
    for k in (20,40):
        result['evaluations'][f'marker-{k}']=summarize(marker,'all-1111-'+str(k),'base')
    result['evaluations']['code-marker']=summarize(marker,'code-all-1111','code-base',True)
    result['suffix_audit']=json.loads((work/'format-audit.json').read_text())
    write_json(work/'analysis.json',result)
