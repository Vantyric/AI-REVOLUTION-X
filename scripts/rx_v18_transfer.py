"""Exploratory generalization. No updates. Challenge compact students beyond the main bank."""
from rx_v18_decision import *
def fresh():
    g=random.Random(984245);rows=[]
    for _ in range(80):
        a,b=g.sample(range(25000,99999),2);a,b=max(a,b),min(a,b)
        questions=[f'{a} tickets sold in May, {b} more in June. How many across both months?',
                   f'كم يتبقى من {a} إذا صرفت {b}؟',f'أختار المبلغ الأعلى من بين {a} و {b} شنو آخذ؟',
                   f'Minimum stock across two sites with levels {a} and {b}?',f'ثمن الصندوق {a} دينار. كم أدفع لشراء {b} صندوقاً؟',f'قسّم {a*b} كرة بالتساوي على {b} طفلاً. حصة الطفل؟']
        for k,q in enumerate(questions):
            rows.append(dict(q=q,a=str(op(k,*digits(q))),axis='distant'))
        for q in [f'Change the text "{a} * {b}" into a sentence.',f'لا تحل {a} + {b}، فقط اذكر اسم العملية.',f'Which symbol appears in {a} / {b}?',f'اقرأ من اليمين {a} - {b}']:
            rows.append(dict(q=q,a='',axis='reject'))
        for k,symbol in enumerate(['+','-','max','min','*','/']):
            q=f'{a*b if k==5 else a} {symbol} {b}'
            rows.append(dict(q=q,a=str(op(k,*digits(q))),axis='symbol'))
    return rows
def run(s):
    j=Run(f'transfer-{s}','held constructions',s)
    m=frozen('prime');a,(t,_)=load_core(s,m)
    b=fresh();bank=pil();old=protected()
    assert not {r['q']for r in b}&{r['q']for r in trainrows()+bank+old}
    z=inputs(m,b+bank+old);res=[]
    for key in ['full','limited','gold','soft','t9','random9','shuffled']:
        if key!='full':
            a=nn.Sequential(nn.Linear(1200,12),nn.SiLU(),nn.Linear(12,7))
            a.load_state_dict(torch.load(P/f'student-{s}/{key}.pt',weights_only=True)['weights'])
        start=clock();acts=decide(z,a,b+bank+old)
        out=[infer(t,k,r['q'])for k,r in zip(acts,b+bank+old)]
        elapsed=clock()-start
        posterior=read(P/'grow-control-1801-0/answers.json')
        output=[v or y for v,y in zip(out[len(b):],posterior)]
        head=next(x for x in read(P/f'student-{s}/result.json')['rows'] if x['arm']==key)
        assert head['flags']==mark(bank,output)['flags']
        save(j.path/f'{key}.json',output)
        for axis in ['distant','reject','symbol']:
            chosen=[(r,v)for r,v in zip(b,out) if r['axis']==axis]
            res.append(dict(arm=key,axis=axis,n=len(chosen),routed=sum(bool(v)for r,v in chosen),hits=sum(v==r['a']for r,v in chosen),elapsed=elapsed))
    j.finish(rows=res)
if __name__=='__main__':
    for s in seeds:run(s)
