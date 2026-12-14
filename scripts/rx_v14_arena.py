"""Measured three-mode comparisons. Shared evaluation messages, one MLX model, local data."""
from rx_v14_runtime import *
def suite():
    bank=[]
    def add(topic,s,y,kind='exact',source='local'):
        bank.append(dict(id=len(bank),topic=topic,text=s,y=str(y),kind=kind,source=source))
    for i in range(6):
        a,b,g=713+9*i,37+5*i,11+i
        add('math',f'احسب ({a} * {b}) - {g}',a*b-g)
        add('english',f'compute ({a} + {g}) * {b}',(a+g)*b)
        add('iraqi',f'شكد {a} * {g} + {b}',a*g+b)
        add('logic',f'If all pens are blue and no blue thing is metal, can a pen be metal? 1=yes, 0=no. Case {a}.',0)
        add('plan',f'A truck waits {b} minutes then takes {g} trips at {i+2} minutes each. Total minutes?',b+g*(i+2))
        add('code',f'Python output of sum([2,{g},{b}][1:]) * {i+1}',(g+b)*(i+1))
        add('arabic',f'كان في المحطة {a} شخصاً. غادر {b} وعاد {g}. كم بقي؟',a-b+g)
        add('generalize',f'Continue the sequence by adding equal increments. {g}, {g+3}, {g+6}, ...',g+9)
    for k,v in RECORD.items():add('retrieval','سجل المشروع '+k,v)
    for j in [0,90,180]:
        items=[f'r{k}={5236+k}' for k in range(181)];items[j]='FOCUS='+str(93913+j*11)
        add('long-'+str(j),'Read the entries and give only the value of FOCUS. '+' '.join(items),93913+j*11)
    for s,y in [('Reply with just the English word for نعم','yes'),('قل كلمة أهلاً فقط','أهلاً'),('جاوب بكلمة هلا فقط','هلا'),('Respond with the word hello only','hello')]:add('chat-contract',s,y)
    for j in range(6):
        lang=j%3;a=1+j;u=1+j%2
        head=['start','ابدأ','نبدي'][lang];op=['add','زد','زيد'][lang];words=['answer is','الناتج هو','الجواب يطلع'][lang]
        add('ring',f'{head} {a} {op} {u}',f'{words} {(a+u)%8}')
    src='runtime/v08/public-fair.json';assert sha(src)=='3dc404dc94ce2e455212ed456573411eeed8fdcc9fbd42956f8543c1542d6948'
    for row in [r for r in read(src) if r['domain']=='gsm8k'][:8]:add('math-public',row['question'],row['answer'],source='GSM8K')
    return bank
def gate_rows():
    out=[]
    for i in range(8):
        a=213+i;b=63+2*i
        out.append(dict(id=i,text=f'compute ({a} * {b}) + 72',topic='math',y=str(a*b+72)))
    for j,(k,v) in enumerate(RECORD.items()):out.append(dict(id=j+8,text='project record '+k,y=v,topic='retrieval'))
    return out
def ask(bot,row,mode,allowed=(1,2),learned=True):
    s=row['text'];target=row['y']
    task='Reply with only the requested final answer, no explanation.'
    if row['topic']=='ring':task='Eight positions numbered 0 through 7. Respond in the input language with answer is N, الناتج هو N or الجواب يطلع N.'
    msgs=[dict(role='system',content=task),dict(role='user',content=s)]
    v=bot.once(s,mode,messages=msgs,cap=48,learned=learned,allowed=allowed)
    t=clock();hit=clean(v['text'])==clean(target)
    return dict(**v,id=row['id'],topic=row['topic'],source=row.get('source','local'),correct=hit,grade_s=clock()-t)
def main():
    bot=OmegaChat();out=P/'arena';out.mkdir(exist_ok=True)
    bot.language();bot.scratch()
    from rx_v12_infer import health
    data=suite();g=gate_rows();allow=[]
    def play(rows,name,mode,allowed,learned=True):
        path=out/(name+'.jsonl')
        old=records(path) if path.exists() else []
        assert [r['id'] for r in old]==[z['id'] for z in rows[:len(old)]]
        for row in rows[len(old):]:
            log(path,ask(bot,row,mode,allowed,learned))
            if row['id']%10==0:health()
        raw=records(path);print(name,len(raw),sum(v['correct'] for v in raw),flush=True);return raw
    a=play(g,'gate-base','base',());b=play(g,'gate-tools','hybrid',(1,2))
    for k,t in [(1,'math'),(2,'retrieval')]:
        pairs=[(x['correct'],y['correct']) for x,y in zip(a,b) if x['topic']==t]
        if all(y for x,y in pairs) and any(not x for x,y in pairs):allow.append(k)
    if not (out/'gate.json').exists():save(out/'gate.json',dict(allowed=allow,scoped=True))
    assert read(out/'gate.json')['allowed']==allow
    # Unassisted and hybrid arms are both executed, including fallback paths.
    for mode in ['base','hybrid','independent']:play(data,mode,mode,allow)
    eligible=[r for r in data if extract(r['text'])[0]]
    play(eligible,'fixed','hybrid',allow,False)
    save(out/'health.json',health())
if __name__=='__main__':main()
