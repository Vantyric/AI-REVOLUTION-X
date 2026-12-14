"""Follow-up after the exposed inference screen. Fresh problem families.
Require >=5 pp paired content gain over matched 192-token direct generation,
positive 95% lower bound, no domain loss, and <=2x time. No deployment."""
from rx_v11_cycle import model,ev,msgs,sys,fcntl,write_json,P,json
from rx_v11_analysis import measures
from revolution_x.research import paired_comparison
from datetime import date,timedelta
import argparse
def cases():
    rows=[]
    def add(f,d,q,a):
        rows.append(dict(id=f'transfer-{len(rows)}',domain=d,group=f,question=q,answer=str(a),messages=msgs(q),scorer='exact'))
    for i,x in enumerate([17,21,32,49,61]):
        add('discount','math',f'A ticket costs {x*5} dollars. Buy {i+3} tickets at 20% off the total. Pay how many dollars? Integer only.',x*4*(i+3))
        add('marbles','math',f'Four blue marbles per {x} red marbles, no other colors. Given {(4+x)*(i+6)} total marbles, how many blue? Integer only.',4*(i+6))
        add('conflict','planning',f'Room A is busy until 09:{x%50:02}, B until 09:{i*9+3:02}. Both free after that. Earliest start using both, no buffer? HH:MM only.',f'09:{max(x%50,i*9+3):02}')
        add('weekday','arabic',f'اليوم الاثنين. بعد {x} يوماً ما رقم اليوم إذا كان الاثنين 1 والأحد 7؟ رقم فقط.',x%7+1)
        add('segments','iraqi',f'عندي {x} متر قماش أريد أقصّه قطع طول كل وحدة {i+2} متر. شكد يبقى بعد ما آخذ أكبر عدد قطع؟ جاوب بعدد الأمتار فقط.',x%(i+2))
        add('zip','trace',f'Python output, integer only. print(sum(a*b for a,b in zip([{x},4,2],[3,-2,{i}])))',3*x-8+2*i)
        add('return','debug',f'Function should return {x} for input {i+8}. Fix C in return 3*n+C. Return only integer C.',x-3*(i+8))
        add('direct','direct',f'Return only the last word in "map {x} {["pear","apple","fig","date","berry"][i]}".',["pear","apple","fig","date","berry"][i])
    return rows

if __name__=='__main__':
    work=P(sys.argv[1])
    work.mkdir(parents=True,exist_ok=True)
    result=[]
    for mode in ['budget','deliberate']:
        rows=cases()
        if mode=='deliberate':
            frozen=json.loads((work.parent/'deliberate-input.json').read_text())[0]['messages'][0]
            for row in rows: row['messages'][0]=frozen
        p=work/(mode+'-input.json')
        if not p.exists(): write_json(p,rows)
        assert rows==json.loads(p.read_text())
        out=work/(mode+'.json')
        ev.limits=lambda r,m:192
        if not out.exists():
            with P('runtime/v08/metal.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                ev.evaluate(argparse.Namespace(model=model,data=p,output=out,checkpoint=None,batch=2,max_tokens=192,selection=None))
        report=json.loads(out.read_text())
        assert [r['question'] for r in report['items']]==[r['question'] for r in rows]
        for r in report['items']: r['correct']=measures(r)['content']
        result.append(report)
    a,b=result
    assert [(r['id'],r['question'],r['answer']) for r in a['items']]==[(r['id'],r['question'],r['answer']) for r in b['items']]
    paired=paired_comparison(a,dict(b,dataset_sha256=a['dataset_sha256']),seed=1112)
    paired['time_ratio']=b['generation_seconds']/a['generation_seconds']
    paired['passes']=paired['time_ratio']<=2 and paired['gain']>=.05 and paired['grouped_ci95'][0]>0 and all(v['candidate']>=v['base'] for v in paired['domains'].values())
    write_json(work/'decision.json',paired)
    print(paired)
