"""New open exploration. Semantic keyword checks do not judge the prose."""
from rx_v16_data import *
def tasks():
    for j in range(12):
        a=41+3*j;b=8+j;lang=['ar','iq','en'][j%3]
        for f,items,y in [
        ('calc',[f'احسب {a}*{b} - {j+1}',f'شكد {a}*{b} - {j+1}',f'compute {a}*{b} - {j+1}'],a*b-j-1),
        ('quantity',[f'اشتريت {a} قلما وأعطيت صديقي {b}. كم بقي؟',f'اشتريت {a} قلم ونطيت {b} لصاحبي. شكد بقى؟',f'I bought {a} pens and gave away {b}. How many remain?'],a-b),
        ('logic',[f'هل {a} من مضاعفات 3؟ أجب 1 لنعم و0 للا.',f'العدد {a} يقبل القسمة على 3؟ اكتب 1 إذا إي و0 إذا لا.',f'Is {a} divisible by three? 1 for yes, 0 for no.'],int(a%3==0)),
        ('plan',[f'لدينا {a} مسافرا وسعة السيارة {b}. ما أقل عدد من الرحلات؟',f'عدنا {a} نفر والسيارة تشيل {b}. شكد سفرة نحتاج بالحد الأدنى؟',f'A car seats {b}. Minimum trips for {a} passengers?'],math.ceil(a/b)),
        ('program',[f'ما ناتج بايثون len(range(0,{a},{b}))؟',f'شنو يطلع ببايثون len(range(0,{a},{b}))؟',f'Output in Python of len(range(0,{a},{b}))?'],len(range(0,a,b))),
        ('direct',[f'أعد الحرف الأخير فقط من R{a}Z{chr(65+j)}',f'اكتب آخر حرف بس من R{a}Z{chr(65+j)}',f'Give only the last character in R{a}Z{chr(65+j)}'],chr(65+j)),
        ('recall',[f'الرمز القديم {b} والجديد {a}. ما الرمز الجديد؟',f'چان الرمز {b} هسه صار {a}. شنو الرمز هسه؟',f'Previous code {b}, current code {a}. Give current code.'],a),
        ('unclear',[f'في الحقيبة {a} كرة. كم منها حمراء؟ أجب ? إذا لم يذكر.',f'بالجنطة {a} كرة. شكد حمر؟ إذا ما تعرف اكتب ?',f'A bag has {a} balls. How many are red? Write ? if unspecified.'],'?')]:
            yield dict(id=f+str(j),family=f,lang=lang,q=items[j%3],a=str(y),kind='exact',split='calibrate' if j<3 else 'new')
    for j,(e,a,u,v,w) in enumerate(facts):
        en,ar,iq=['Tell me one fact about '+e+'.','أعطني معلومة عن '+a+'.','گلي شغلة عن '+a+'.']
        yield dict(id='fact'+str(j),family='concept' if j>=21 else 'rephrase',lang=['ar','iq','en'][j%3],q=[ar,iq,en][j%3],a=[v,w,u][j%3],kind='phrase',split='new')
    for j,(q,y) in enumerate([('Explain evaporation in one sentence.','vapor'),('Why do we see the moon?','light'),('Write about a lost cat.','cat'),('Why does a compass work?','magnet'),('اشرح دورة الماء بجملة.','تبخر'),('ما الذي يجعلنا نرى القمر؟','ضوء'),('احك قصة عن طائر.','طائر'),('لماذا نحتاج الاختبارات البرمجية؟','خطأ'),('علّمني شلون أرتب يومي','وقت'),('ليش تمطر؟','مي'),('احچيلي قصة عن سمچة','سمچ'),('شلون أتعلم أكتب برنامج؟','مثال')]):
        yield dict(id='open'+str(j),family='open',lang=['en','ar','iq'][j//4],q=q,a=y,kind='keyword',split='open')
def tutors():
    # Digit choices reorder per example. No answers are provided to a reference.
    pairs=[('France','Paris'),('Italy','Rome'),('Spain','Madrid'),('Japan','Tokyo'),('Iraq','Baghdad'),('Egypt','Cairo'),('Canada','Ottawa'),('Brazil','Brasilia'),('Greece','Athens'),('Germany','Berlin'),('Kenya','Nairobi'),('Peru','Lima'),('India','New Delhi'),('Thailand','Bangkok'),('China','Beijing'),('Austria','Vienna')]
    for i,(country,capital) in enumerate(pairs):
        for k in range(8):
            cities=[pairs[(i+t)%16][1] for t in [0,1+k,9+(k%3),12+k%4]]
            random.Random(i*128+k+15).shuffle(cities)
            stem=[f'Which city is the capital of {country}?',f'Capital of {country}?',f'Name the capital city of {country}.',f'What is the capital of {country}?'][min(k//2,3)]
            if k==7:stem=f'Choose the capital for the country {country}.'
            q=stem+' '+' '.join(f'{j}={c}' for j,c in enumerate(cities))
            yield dict(id=f'{i}-{k}',q=q,a=cities.index(capital),split=('teach' if k<6 else 'transfer'),country=country,capital=capital)
def judge(r,t):
    norm=lambda s:' '.join(s.strip().lower().translate(str.maketrans('٠١٢٣٤٥٦٧٨٩','0123456789')).split())
    t=norm(t);y=norm(r['a'])
    if r['kind']=='exact':return int(t==y)
    return int(y in t)
def repeated(t):
    w=t.split();return len(w)>5 and len(set(w))/len(w)<.35
def grade(a,o):
    return [dict(id=r['id'],family=r['family'],lang=r['lang'],split=r['split'],hit=judge(r,t),answered=bool(t.strip()),repeat=repeated(t),length=len(t),invalid='�' in t)for r,t in zip(a,o,strict=True)]
if __name__=='__main__':
    bank=list(tasks());teacher=list(tutors());train=read(C/'train.json')
    assert len({r['q']for r in bank})==len(bank)
    assert not set(r['q']for r in train)&set(r['q']for r in bank+teacher)
    assert not {r['q']for r in teacher if r['split']=='teach'}&{r['q']for r in teacher if r['split']=='transfer'}
    save(P/'bank.json',bank);save(P/'tutors.json',teacher)
    print(len(bank),len(teacher))
