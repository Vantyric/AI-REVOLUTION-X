"""Live, fresh invocations of the operator interface. A failure here does not change promotion rules."""
from rx_v14_runtime import *
if __name__=='__main__':
    bot=OmegaChat();root=P/'live';root.mkdir()
    def run_action(label,line,check):
        t=clock();out=bot.command(line);ok=bool(check(out))
        log(root/'demo.jsonl',dict(action=label,output=out,passed=ok,seconds=clock()-t))
        print(label,ok,flush=True)
    run_action('capabilities','اختبر قدراتك.',lambda x:x['passed']==2)
    run_action('ten','نفذ عشر مهام بالتزامن | '+';'.join(f'{i} * 15' for i in range(7,17)),lambda x:list(map(int,x))==[i*15 for i in range(7,17)])
    run_action('multiple','حل هذه المسألة بعدة مسارات 13 * 47 - 7',lambda x:x['verified']=='604')
    run_action('compare','اقرأ هذه النتائج وقارنها 17 * 9 | 154 153 152 153',lambda x:'153' in x and 'المطابقة 2' in x)
    run_action('modes','قارن نموذجك الحالي بالأساس | احسب 823 * 31',lambda x:len(x)==3 and x[1]['text']=='25513' and x[2]['engine']=='abstain')
    run_action('usage','اعرض مقدار الوقت والذاكرة التي استخدمتها',lambda x:x['rss_high_water_bytes']>0 and len(x['recent'])==5)
    run_action('learn','طور نفسك في الرياضيات',lambda x:x['delta']>0 and not x['approved'] and x['scores']['active'][1]==256)
    run_action('blocked','نفذ دورة تطوير بحثية',lambda x:isinstance(x,str) and 'استُهلكت' in x)
    run_action('last','اعرض نتائج التطوير الأخير',lambda x:x['saved_research'])
    for name,s in [('arabic','أجب بكلمة واحدة. ما عاصمة العراق؟'),('english','Answer in one word. What is the capital of Iraq?'),('code','Give a Python expression that triples x. No commentary.'),('logic','If no A is B and every C is A, can a C be B? Reply yes or no.')]:
        y=bot.once(s,'hybrid',history=True)
        log(root/'conversation.jsonl',dict(topic=name,**y))
        print(name,y['text'][:90])
    from rx_v12_infer import health
    save(root/'health.json',health())
