"""Ten loopback clients, no cookies or text kept in reports."""
from rx_v16_http import post,url
from rx_v18_common import *
from rx_v18_expand import norm
import concurrent.futures,threading

def connect():
    res,body=post('/api/status')
    info=json.loads(body)
    assert info['build']=='RX-GENESIS-EVOLUTION-1.8-local'
    headers={'Origin':url,'Cookie':res.getheader('Set-Cookie').split(';')[0],'X-RX-Local':'1','X-RX-Session':info.pop('session')}
    return headers,info

def main(label):
    clients=[connect() for _ in range(10)]
    headers,info=clients[0]
    assert len({p['X-RX-Session']for p,_ in clients})==10
    payload=dict(mode='independent',text='Hello')
    checks=[post('/api/run',payload,h)[0].status for h in ({},{**headers,'Origin':'http://invalid.example'},{**headers,'Host':'invalid.example'},{**headers,'Cookie':clients[1][0]['Cookie']})]
    checks+=[post('/api/run',dict(payload,mode='lab'),headers)[0].status,post('/api/run',dict(payload,action='learn',text='even'),headers)[0].status]
    assert checks==[403]*4+[400]*2
    for action,text in [('learn','unlisted'),('prose','Hello'),('trial','42')]:
        assert post('/api/run',dict(payload,action=action,text=text,confirm=action=='learn'),headers)[0].status==400
    assert post('/api/run',dict(payload,mode='learning'),headers)[0].status==400
    def run(q,idx=0,hist=(),mode='independent'):
        t=clock()
        res,body=post('/api/run',dict(text=q,mode=mode,history=hist),clients[idx][0])
        assert res.status==200,res.status
        events=list(map(json.loads,body.splitlines()))
        meta=events[-1]['done']
        text=''.join(e.get('delta','')for e in events).strip()
        if mode=='independent':assert not meta['reference'] and meta['engine'] in ('RX-GENESIS PRIME','خارج النطاق')
        return text,dict(wall=clock()-t,deltas=len(events)-1,**{k:meta.get(k)for k in ('ttft','seconds','tps','rss','engine','batch','abstained','reference','history_turns','params','checkpoint')})
    valid=read(P.parent/'v16/corpus/valid.json')
    prompts=[v['q']for v in valid[:10]]
    def client(i):
        hist=[dict(role='user',content='Hello'),dict(role='assistant',content='Session '+str(i))]
        return run(prompts[i],i,hist)
    serial=[client(i)for i in range(10)]
    assert all(m['batch']==1 for _,m in serial),[m['engine'] for _,m in serial]
    trials=[]
    with concurrent.futures.ThreadPoolExecutor(10) as pool:
        for rep in range(5):
            barrier=threading.Barrier(10,timeout=20)
            def sync(i):
                barrier.wait()
                return client(i)
            t=clock()
            batch=list(pool.map(sync,range(10)))
            matches=sum(a==b for (a,_),(b,_)in zip(batch,serial))
            trials.append(dict(seconds=clock()-t,matches=matches,width=max(m['batch']for _,m in batch),streams=[m for _,m in batch]))
            assert matches==10
    bank=[]
    for z in read(P/'data/pilot.json'):
        a,v=run(z['q'])
        bank.append(dict(**v,hit=0 if v['abstained']else int(bool(z['a']) and norm(z['a'])==norm(a))))
    after=connect()[1]
    assert after['loaded']==info['loaded']
    save(P/(label+'.json'),dict(info=info,checks=checks,serial=[m for _,m in serial],trials=trials,bank=bank))
    print('widths',[x['width']for x in trials],'pilot',sum(v['hit'] for v in bank),sum(not v['abstained'] for v in bank),'loaded',after['loaded'])
if __name__=='__main__':main(sys.argv[1])
