"""Batch throughput in a single MLX instance and on the standalone CPU weights."""
from rx_v14_core import *
def gpu():
    from rx_v12_infer import setup,health,batch_generate,mx
    m,tok=setup();m.eval();root=P/'metal';root.mkdir()
    tasks=[f'{6329+7*i}' for i in range(16)]
    messages=[[dict(role='user',content='Return exactly these four digits without additional text. '+s)] for s in tasks]
    for size in [1,2,4,8,10,16]:
        times=[]
        for trial in range(3):
            health();start=clock();prep=0;n=0;res=[];lat=[];inp=0
            for i in range(0,len(tasks),size):
                t=clock()
                xs=[tok.apply_chat_template(msg,tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False) for msg in messages[i:i+size]]
                prep+=clock()-t;inp+=sum(map(len,xs))
                y=batch_generate(m,tok,xs,max_tokens=8,completion_batch_size=size,prefill_batch_size=size,return_token_ids=True)
                n+=sum(map(len,y.token_ids));res.extend(y.texts);lat.extend([clock()-t]*len(xs))
            times.append(dict(seconds=clock()-start,prep=prep,latency=lat,outputs=n,inputs=inp,hits=sum(r.strip()==v for r,v in zip(res,tasks,strict=True)),responses=res,**health()))
        log(root/'bench.jsonl',dict(size=size,n=len(tasks),trials=times))
        print(size,[(v['hits'],round(v['seconds'],2)) for v in times])
def cpu():
    from rx_v14_runtime import OmegaChat
    from rx_v14_genesis import torch,make
    m=OmegaChat().scratch();x,y,_=make(480,3191,[1,2,3],True)
    root=P/'cpu';root.mkdir()
    with torch.no_grad():
        ref=m(x)
        for size in (1,2,4,8,10,16):
            times=[]
            for _ in range(4):
                t=clock();out=[];lat=[]
                for z in x.split(size):
                    a=clock();out.append(m(z));lat.extend([clock()-a]*len(z))
                pred=torch.cat(out);elapsed=clock()-t
                times.append(dict(seconds=elapsed,hits=int((pred==y).all(1).sum()),disagreements=int((pred!=ref).any(1).sum()),
                                  p50=float(np.median(lat)),p95=float(np.quantile(lat,.95)),**limits()))
            log(root/'bench.jsonl',dict(size=size,n=len(x),trials=times))
if __name__=='__main__':gpu() if sys.argv[1]=='gpu' else cpu()
