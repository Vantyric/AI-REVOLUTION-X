"""Unseen wording, familiar target strings. No transcript recording."""
from rx_v17_http import *
from rx_v16_data import facts
def collect():
    h,info=connect();assert not info['loaded']
    examples=read(P.parent/'v16/corpus/valid.json')
    train={v['q']for v in read(P.parent/'v16/corpus/train.json')}
    results=[]
    for j,(en,ar,*_)in enumerate(facts[:21]):
        for lang,q in [('ar','أوجز معلومة عن '+ar+'؟'),('iq','كلي شغلة تخص '+ar+'؟'),('en','Please summarize '+en+' for me.')]:
            assert q not in train
            exp=next(v['a']for v in examples if v['lang']==lang and v['family']=='science-'+str(j))
            r,data=post('/api/run',dict(mode='independent',text=q),h)
            ev=list(map(json.loads,data.splitlines()))
            a=''.join(v.get('delta','')for v in ev).strip()
            m=ev[-1]['done'];assert m['reference']==False
            results.append(dict(idx=j,lang=lang,answered=not m.get('abstained'),hit=a==exp,seconds=m['seconds'],ttft=m.get('ttft'),tps=m.get('tps'),engine=m['engine']))
    assert not connect()[1]['loaded']
    save(P/'near-http.json',results)
    for lang in ['ar','iq','en']:
        print(lang,sum(v['hit']for v in results if v['lang']==lang),sum(v['answered']for v in results if v['lang']==lang))
if __name__=='__main__':collect()
