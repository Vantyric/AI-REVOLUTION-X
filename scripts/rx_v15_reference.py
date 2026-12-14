"""One foundation at a time. Timings include queue from collective submission."""
from rx_v13_qwen import setup,health,mx
from mlx_lm.generate import BatchGenerator
from rx_v15_common import *
from rx_v15_learn import prompt
def foundation(name):
    if name=='4':return setup()
    assert name=='9'
    import rx_v12_infer as api,fcntl
    from rx_v09_train import load,snapshot
    api.start=clock();api.lock=open('runtime/v08/metal.lock','a')
    fcntl.flock(api.lock,fcntl.LOCK_EX|fcntl.LOCK_NB);api.initial=snapshot()
    assert api.initial['host_available_bytes']>=8*G
    mx.set_memory_limit(12*G);mx.set_cache_limit(2*G)
    info=read('runtime/v11/screen/reference-9.json')
    for f,h in info['shard_sha256'].items():assert sha(Path(info['path'])/f)==h
    health();return load(info['path'])
def run(m,tok,name,rows,width,cap,sorted_queue=False):
    d=P/name;d.mkdir()
    save(d/'recipe.json',dict(name=name,git=git(),source=sha(__file__),inputs=hashlib.sha256(json.dumps(rows).encode()).hexdigest(),width=width,cap=cap,sort=sorted_queue))
    t=clock()
    inputs=[tok.apply_chat_template(r['messages'],tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False) for r in rows]
    assert max(map(len,inputs))<3000
    order=list(range(len(rows)))
    if sorted_queue:order.sort(key=lambda j:len(inputs[j]))
    gen=BatchGenerator(m,stop_tokens=[[int(k)] for k in tok.eos_token_ids],completion_batch_size=width,prefill_batch_size=min(width,4),max_tokens=cap)
    times=[[] for i in rows];ids=[[] for i in rows];responses={}
    try:
        lookup=dict(zip(gen.insert([inputs[j] for j in order]),order,strict=True))
        check=t
        while group:=gen.next_generated():
            now=clock()
            for r in group:
                i=lookup[r.uid]
                if r.finish_reason!='stop':
                    times[i].append(now-t);ids[i].append(r.token)
                if r.finish_reason is not None:
                    row=dict(id=rows[i]['id'],text=tok.decode(ids[i]),tokens=ids[i],n=len(ids[i]),prompt=len(inputs[i]),at=times[i],done=now-t,ttft=times[i][0] if times[i] else now-t,finish=r.finish_reason)
                    row['prefix']={str(k):tok.decode(ids[i][:k]) for k in (48,96)}
                    row['second']=tok.decode(ids[i][:sum(a<=row['ttft']+1 for a in times[i])])
                    responses[i]=row;log(d/'output.jsonl',row)
            if now-check>8:health();check=now
    finally:gen.close()
    duration=clock()-t
    assert len(responses)==len(rows)
    result=dict(seconds=duration,n=len(rows),tokens=sum(map(len,ids)),**health())
    for metric in ('done','ttft'):
        result[metric]=np.percentile([v[metric] for v in responses.values()],[50,95]).tolist()
    save(d/'result.json',result);print(name,len(rows),round(duration,3),result['tokens'],result['peak'])
    return [responses[i] for i in range(len(rows))]
if __name__=='__main__':
    n=sys.argv[1];m,tok=foundation(n);m.eval()
    for job in sys.argv[2:]:
        if job=='teach':
            a=read(P/'teach.json')
            rows=[dict(id=str(j),messages=prompt(r[0])) for j,r in enumerate(a)]
            run(m,tok,n+'-teach',rows,8,8)
        elif job=='speed':
            a=read(P/'speed.json')
            for rep in range(2):
                for width in ([1,2,4,8,10,16] if not rep else [16,10,8,4,2,1]):
                    for order in (False,True) if width in (4,10) else [False]:
                        run(m,tok,f'{n}-speed-{rep}-{width}-{int(order)}',a,width,64,order)
        else:
            a=read(P/(job+'.json'));run(m,tok,n+'-'+job,a,8,192)
