"""Bounded live queue for ONE pinned CPU model. All token state is request-local."""
import queue,threading,time
from rx_v16_live import LocalPrime, GEN
from rx_v16_prime import torch,nn,L,encode,decode
from rx_v17_common import P,Run,read,mean,np,clock
class Request:
    def __init__(self,m,text,history=(),cap=64):
        self.start=clock();self.turns=0;self.seq=m.prefix(text)
        for j in range(len(history)-2,-1,-2):
            pair=m.prefix(history[j]['content'])+encode(' '+history[j+1]['content'])+[m.eos]
            if len(pair)+len(self.seq)>L-32:break
            self.seq=pair+self.seq;self.turns+=1
        self.cap=cap;self.n=len(self.seq);self.events=queue.Queue(68)
        self.cancel=threading.Event()
        self.first=None;self.prev='';self.out=[];self.conf=[];self.width=0;self.steps=0
    def advance(self,m,v,c,w):
        if self.cancel.is_set():return True
        self.steps+=1
        if self.first is None:self.first=clock()-self.start
        self.width=max(self.width,w)
        loop=False;invalid=False
        if v<m.eos:
            self.out.append(v);self.seq.append(v);self.conf.append(c)
            loop=any(len(self.out)>=5*k and self.out[-5*k:]==self.out[-k:]*5 for k in range(1,7))
            t=decode(self.out).rstrip('\ufffd').lstrip()
            invalid=not t.startswith(self.prev)or '\ufffd'in t
            if not invalid and not loop and len(t)>len(self.prev):
                self.events.put_nowait(dict(delta=t[len(self.prev):]));self.prev=t
        if v>=m.eos or loop or invalid or self.steps>=self.cap:
            dt=clock()-self.start
            if not self.prev:self.events.put_nowait(dict(delta='لم يولّد النموذج نصاً قابلاً للعرض.'))
            low=not self.conf or mean(self.conf)<.83 or loop or invalid or '\ufffd'in decode(self.out)
            self.events.put_nowait(dict(done=dict(engine=GEN,independent=True,reference=False,params=1092966,
                systems=['PRIME × 2','CPU · BPE','فحص المفردات',f'دفعة حتى {self.width}'],checkpoint='2560 • v1.6',
                status='research',mode='independent',action='chat',router_params=0,history_turns=self.turns,
                seconds=dt,ttft=self.first,input_tokens=self.n,output_tokens=self.steps,tps=self.steps/dt,
                batch=self.width,repetition_stop=loop,truncated=self.steps>=self.cap,uncertain=low,abstained=not self.prev)))
            return True
        return False
class Scheduler:
    def __init__(self,prime,width=10):
        self.m=prime.model;self.pin=prime.spec['hash'];self.width=width
        self.queue=queue.Queue(32)
        self.active=[]
    @torch.inference_mode()
    def tick(self):
        while len(self.active)<self.width:
            try:self.active.append(self.queue.get_nowait())
            except queue.Empty:break
        self.active=[r for r in self.active if not r.cancel.is_set()]
        if not self.active:return
        x=nn.utils.rnn.pad_sequence([torch.tensor(r.seq[-L:])for r in self.active],batch_first=True)
        logits=self.m(x)[torch.arange(len(x)),[min(L,len(r.seq))-1 for r in self.active]]
        conf,v=logits.softmax(-1).max(1)
        self.active=[r for r,i,c in zip(self.active,v.tolist(),conf.tolist())if not r.advance(self.m,i,c,len(x))]
    def run(self):
        while True:
            if not self.active:
                self.active.append(self.queue.get())
                time.sleep(.004)
            try:self.tick()
            except Exception:
                for req in self.active:
                    if not req.cancel.is_set():req.events.put_nowait(dict(error='تعذّر التوليد المحلي.'))
                self.active=[]
    def start(self):
        threading.Thread(target=self.run,daemon=True,name='prime-batcher').start()
def bench():
    from rx_v17_lm import V
    job=Run('queue','scheduler',1701)
    model=LocalPrime();m=model.model
    vs=read(V/'corpus/valid.json');ps=read(P/'pilot.json')
    bank=vs[::7]+ps[::35]
    def evaluate(w,drop=None):
        srv=Scheduler(model,w);t=clock()
        requests=[Request(m,r['q'],[]if i%3==0 else [dict(content='Tell me something about the water cycle.'),dict(content='Water can change between ice, liquid and vapor.')]*(i%3),48)for i,r in enumerate(bank)]
        for r in requests:srv.queue.put(r)
        ticks=0
        while srv.active or not srv.queue.empty():
            srv.tick();ticks+=1
            if ticks==1 and drop is not None:requests[drop].cancel.set()
        dt=clock()-t
        ans=[v.prev.strip()for v in requests];ms=[v.first for v in requests if v.first]
        end=[q['done']['seconds']for v in requests for q in list(v.events.queue)if 'done'in q]
        from rx_v17_bank import grade
        return dict(width=w,n=len(bank),mean_in=mean(v.n for v in requests),max_in=max(v.n for v in requests),seconds=dt,rate=len(bank)/dt,p50=np.median(end).item(),p95=np.quantile(end,.95).item(),ttft=mean(ms),
            hits=sum(grade(r,a)if 'mode'in r else int(r['a']==a)for r,a in zip(bank,ans)),answers=ans)
    rows=[]
    for rep in range(5):
        for w in ([1,2,4,8,10,16]if rep%2==0 else [16,10,8,4,2,1]):
            row=evaluate(w)
            if not rows:base=row['answers']
            row.update(same=sum(u==v for u,v in zip(row['answers'],base)),rep=rep);rows.append(row)
    dropped=evaluate(10,0)
    job.finish(rows=rows,cancel_same=sum(u==v for u,v in zip(dropped['answers'][1:],base[1:])),cancel_n=len(base)-1)
if __name__=='__main__':bench()
