"""Loopback evaluation. Never store session, request bodies or generated text."""
from http.client import HTTPConnection
from rx_v16_probes import judge
from rx_v16_common import P, clock, read, save, sys
url='http://localhost:8742'

def post(path, payload=None, headers=None):
    con=HTTPConnection('127.0.0.1',8742,timeout=165)
    import json
    con.request('POST' if payload else 'GET',path,json.dumps(payload) if payload else None,
                {'Host':'localhost:8742','Content-Type':'application/json',**(headers or {})})
    resp=con.getresponse()
    data=resp.read()
    con.close()
    return resp,data

def main():
    import json
    resp,body=post('/api/status')
    s=json.loads(body)
    assert s['build']=='RX-GENESIS-PRIME-1.6-local'
    headers={'Origin':url,'Cookie':resp.getheader('Set-Cookie').split(';')[0],'X-RX-Local':'1','X-RX-Session':s.pop('session')}
    payload=dict(mode='independent',text='Hello')
    security=[post('/api/run',payload,h)[0].status for h in ({},{**headers,'Origin':'http://invalid.example'},{**headers,'Host':'invalid.example'})]
    assert security==[403]*3
    ks=sys.argv[1]
    assert ks in ('4','9') and ks+'B' in s['qwen']
    evidence={}
    def run(row,mode):
        start=clock()
        resp,body=post('/api/run',dict(mode=mode,text=row['q']),headers)
        assert resp.status==200,resp.status
        events=[json.loads(line)for line in body.splitlines()]
        meta=events[-1]['done']
        text=''.join(t.get('delta','') for t in events).strip()
        if mode=='independent':
            assert not meta['reference'] and meta['engine']in ('RX-GENESIS PRIME','خارج النطاق')
        return dict(engine=meta['engine'],hit=0 if meta.get('abstained')else judge(row,text),
          answered=not meta.get('abstained',False),n=len(events)-1,wall=clock()-start,
          **{k:meta.get(k)for k in ['reference','params','seconds','ttft','output_tokens','tps','rss','mlx_peak','uncertain']})
    if ks=='4':
        for k,rows in [('near',read(P/'corpus/valid.json')),('bank',[r for r in read(P/'bank.json') if r['split']!='calibrate'])]:
            evidence[k]=[run(dict(kind='exact',**r) if k=='near' else r,'independent')for r in rows]
            print(k,len(rows),sum(v['hit']for v in evidence[k]),sum(v['answered']for v in evidence[k]))
    ref=run(dict(q='Reply with just the number. What is 7 plus 5?',kind='exact',a='12'),'base')
    assert ref['reference'] and ref['params']==s['qparams']
    if ks=='9':
        history=[]
        for question in ['Respond with one short sentence in English. Name the largest planet in the solar system.','What is its name in Arabic? Give just the name.']:
            response,body=post('/api/run',dict(mode='base',text=question,history=history),headers)
            events=[json.loads(line) for line in body.splitlines()]
            reply=''.join(t.get("delta","")for t in events).strip()
            evidence.setdefault("followup",[]).append(dict(expected=('Jupiter'if not history else 'المشتري')in reply,
                 turns=events[-1]['done']['history_turns'],seconds=events[-1]['done']['seconds']))
            history.extend([dict(role='user',content=question),dict(role='assistant',content=reply)])
        print(evidence['followup'])
    save(P/('http-'+ks+'.json'),dict(info=s,security=security,ref=ref,**evidence))
    print(ref)
if __name__=='__main__':main()
