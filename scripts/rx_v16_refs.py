"""Serial offline reference traces. Cold process, forced choice and free responses."""
from rx_v16_probes import *
import gc
from rx_v15_reference import foundation,health,mx
from mlx_lm import stream_generate
def verify(k):
    if k=='4':
        home=Path(read('runtime/v11/model-paths.json')['base']);cfg=read('configs/v10/foundation-mlx.json')
        assert home.name==cfg['revision']
        for f,e in cfg['files'].items():assert sha(home/f)==e['sha256']
    else:
        home=Path(read('runtime/v11/screen/reference-9.json')['path'])
        assert sha('configs/v15/reference-nine.json')=='8f09486c10c06756960920cb9b9a41fe515d52306b8f5f6ea3ebdb26414ed627'
        assert {p.name:sha(p) for p in home.iterdir() if p.is_file()}==read('configs/v15/reference-nine.json')
def run(k):
    d=P/('ref-'+k);d.mkdir();t=clock();verify(k);check=clock()-t
    t=clock();m,tok=foundation(k);m.eval();mx.eval(m.parameters());load=clock()-t
    def msg(q,s):
        return tok.apply_chat_template([dict(role='system',content=s),dict(role='user',content=q)],tokenize=True,return_dict=False,enable_thinking=False,add_generation_prompt=True)
    teacher=read(P/'tutors.json');digits=[tok.encode(str(i),add_special_tokens=False) for i in range(4)]
    assert max(map(len,digits))==1
    cols=mx.array([x[0]for x in digits]);t=clock();hits=[0,0]
    for j in range(0,len(teacher),4):
        chunk=teacher[j:j+4];v=[msg(r['q'],'Choose the correct option. Return only the digit.')for r in chunk]
        ids=mx.array([p+[0]*(max(map(len,v))-len(p))for p in v])
        probs=mx.softmax(m(ids)[mx.arange(len(v)),mx.array([len(x)-1 for x in v])][:,cols].astype(mx.float32),axis=-1).tolist()
        for r,prob in zip(chunk,probs):
            idx=int(np.argmax(prob));hits[int(r['split']=='transfer')]+=int(idx==r['a'])
            log(d/'choices.jsonl',dict(id=r['id'],p=prob,top=idx))
        if j%24==0:health()
    teacher_s=clock()-t;print('choices',k,hits,round(teacher_s,2))
    out=[];questions=read(P/'bank.json');t=clock()
    for i,r in enumerate(questions):
        if i%8==0:health()
        text='Respond with just the final answer, no explanation. Use ASCII digits.' if r['kind']=='exact' else 'Give one concise sentence in the user language.'
        s=clock();x=msg(r['q'],text);parts=[];first=None
        for z in stream_generate(m,tok,x,max_tokens=48):
            if first is None:first=clock()-s
            parts.append(z.text)
        y=''.join(parts).strip()
        v=dict(id=r['id'],out=y,correct=judge(r,y),ttft=first,elapsed=clock()-s,n=z.generation_tokens)
        log(d/'chat.jsonl',v);out.append(v)
    warm=clock()-t;usage=health();t=clock()
    del m,tok;gc.collect();mx.synchronize();mx.clear_cache();release=clock()-t
    res=dict(git=git(),source=sha(__file__),model=k,check=check,load=load,teacher_s=teacher_s,choices=hits,
       warm=warm,n=len(out),unload=release,**usage)
    save(d/'result.json',res);print(k,round(load,3),round(warm,3),usage['peak'])
if __name__=='__main__':run(sys.argv[1])
