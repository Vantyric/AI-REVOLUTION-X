"""One greedy stream, token prefixes and fixed-time prefixes. No regeneration, no automatic adoption."""
from rx_v14_bank import *
from rx_v12_infer import setup,health,mx,linear_to_lora_layers
from rx_v12_train import param,setp
from mlx_lm import stream_generate
def run(m,tok,msg,cap=96):
    start=clock()
    ids=tok.apply_chat_template(msg,tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
    prep=clock()-start;chunks=[];times=[]
    for r in stream_generate(m,tok,ids,max_tokens=cap):
        times.append(clock()-start);chunks.append(r.text)
    return dict(chunks=chunks,times=times,prep=prep,ttft=times[0],first_text=next((t for t,x in zip(times,chunks) if x),None),
        seconds=clock()-start,inp=r.prompt_tokens,n=r.generation_tokens,in_tps=r.prompt_tps,out_tps=r.generation_tps,stop=r.finish_reason,peak=r.peak_memory)
def summarize(r,stream,role):
    full='';first=None;marks={}
    for j,(x,t) in enumerate(zip(stream['chunks'],stream['times']),1):
        full+=x
        if first is None and judge(r,full,role)['primary']:first=t
    for k in ([48,96,192,'1s'] if role=='short' else [48,'1s']):
        n=sum(t<=1 for t in stream['times']) if k=='1s' else k
        marks[str(k)]=judge(r,''.join(stream['chunks'][:n]),role)
    return dict(first_correct_prefix=first,marks=marks)
if __name__=='__main__':
    m,tok=setup();m.freeze();mx.random.seed(1421)
    rows=read(P/'dev.json')
    out=P/'frozen';out.mkdir(exist_ok=True)
    # Actual unadapted foundation first, each adapter replaces every trainable weight.
    for arm in ['base','1313','1663']:
        if arm=='1313':linear_to_lora_layers(m,4,dict(rank=8,scale=8.,dropout=0.))
        if arm!='base':
            root=Path('runtime/v13')/('q-trace-'+arm)
            state=read(root/'step-000126.state.json');path=root/state['weights']
            assert sha(path)==state['weights_sha256']
            w=mx.load(str(path));assert set(param(m))==set(w);setp(m,w);mx.eval(m.parameters())
        m.eval()
        for role in ('direct','short'):
            path=out/f'{arm}-{role}.jsonl'
            old=records(path) if path.exists() else []
            idx=list(range(len(rows)));random.Random(2029).shuffle(idx)
            assert [z['id'] for z in old]==[rows[i]['id'] for i in idx[:len(old)]]
            for j,i in enumerate(idx[len(old):],len(old)):
                r=rows[i];v=run(m,tok,prompt(r,role),192 if role=='short' else 48)
                log(path,dict(id=r['id'],family=r['family'],domain=r['domain'],role=role,**v,**summarize(r,v,role)))
                if j%8==0:health()
            a=records(path);print(arm,role,{k:sum(x['marks'][k]['primary'] for x in a) for k in a[0]['marks']},flush=True)
    save(out/'health.json',health())
