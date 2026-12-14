"""Local-only original model. Optional reference is explicitly configured and offline."""
import os,hashlib,threading,secrets,resource
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from skills import *
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TRANSFORMERS_OFFLINE='1')
PORT=8742
def verified(file):
    p=ROOT/file
    if hashlib.sha256(p.read_bytes()).hexdigest()!=read(ROOT/'weights.json')[file]:raise ValueError('weight integrity')
    return torch.load(p,map_location='cpu',weights_only=True)
def load():
    global model,gate,L,abc,params
    ck=verified('cognition.pt');L=ck['cfg'][-1];abc=ck['abc']
    model=Model(*ck['cfg']);model.load_state_dict(ck['weights']);model.eval()
    gate=controller();gate.load_state_dict(verified('operations.pt')['weights']);gate.eval()
    params=sum(v.numel() for v in model.parameters())
def ref(q):
    from transformers import AutoModelForCausalLM,AutoTokenizer
    path=os.environ['RX_REFERENCE']
    cfg=read(Path(path)/'config.json')
    if cfg.get('model_type')!='qwen3' or cfg.get('hidden_size',0)>1024 or cfg.get('num_hidden_layers',0)>32 or cfg.get('vocab_size',0)>160000:raise ValueError()
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    m=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,use_safetensors=True,trust_remote_code=False)
    ids=tok.apply_chat_template([dict(role='user',content=q)],return_tensors='pt',return_dict=True,add_generation_prompt=True)
    y=m.generate(**ids,max_new_tokens=64,do_sample=False)
    return tok.decode(y[0,ids['input_ids'].size(1):],skip_special_tokens=True),m.num_parameters()
def learn(goal):
    if goal not in ('even','high'):raise ValueError()
    started=time.perf_counter()
    torch.manual_seed(1901)
    head=nn.Linear(10,2);opt=torch.optim.AdamW(head.parameters(),lr=.04)
    def examples(a,b):
        n=torch.arange(a,b)
        return F.one_hot(n%10,10).float(),(n%2==0 if goal=='even'else n%10>4).long()
    x,y=examples(100,400);u,v=examples(7100,7280)
    def score():return int((head(u).argmax(1)==v).sum())
    before=score();base=reply(model,abc,['Hello','مرحبا','شلونك؟'],L)
    for i in range(80):
        opt.zero_grad();loss=F.cross_entropy(head(x),y);loss.backward();opt.step()
        if i%10==0:yield {'progress':i}
    after=score();stable=base==reply(model,abc,['Hello','مرحبا','شلونك؟'],L)
    d=ROOT.parent/'runtime'/'sessions'/secrets.token_hex(12);d.mkdir(parents=True,mode=0o700)
    torch.save(dict(weights=head.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),goal=goal,seconds=time.perf_counter()-started,peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,step=80,before=before,after=after,stable=stable),d/'trial.pt')
    yield dict(delta=f'{goal} · {before}/180 → {after}/180 · 3 prompts stable = {stable} · isolated')
nonce=secrets.token_hex(32);lock=threading.Lock();used=False
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def origin(self):return self.headers.get('Host')in ('localhost:8742','127.0.0.1:8742')
    def headers_for(self,mime):
        self.send_response(200);self.send_header('Content-Type',mime+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'unsafe-inline'; script-src 'nonce-"+nonce+"'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
    def do_GET(self):
        if not self.origin()or self.path!='/':return self.send_error(404)
        self.headers_for('text/html');self.wfile.write((ROOT/'index.html').read_text().replace('NONCE',nonce).encode())
    def emit(self,v):self.wfile.write((json.dumps(v)+'\n').encode());self.wfile.flush()
    def do_POST(self):
        global used
        if not self.origin()or self.path!='/run'or self.headers.get('Origin')!='http://'+self.headers['Host']or self.headers.get('X-Local')!=nonce:return self.send_error(403)
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<12000:raise ValueError()
            data=json.loads(self.rfile.read(n));q=data['q'];mode=data['mode']
            if not isinstance(q,str)or not 0<len(q)<=450 or mode not in ['Independent','Tools','Research','Learning','Reference','Synergy']:raise ValueError()
            if mode in ('Learning','Reference','Synergy')and data.get('agree')is not True:raise ValueError()
        except Exception:return self.send_error(400)
        if not lock.acquire(False):return self.send_error(409)
        try:
            first=None;tokens=0
            self.headers_for('application/x-ndjson');t=time.perf_counter();engine='Cognition 1.9';count=params;tool=''
            if mode=='Learning':
                if used or q not in ('even','high'):return self.emit(dict(error='One trial per launch · even / high'))
                used=True;engine='Digit head';count=22;tool='last digit'
                for v in learn(q):self.emit(v)
            else:
                answer=''
                if mode in ('Research','Tools','Synergy'):
                    conf,k=gate(features(q)).softmax(0).max(0)
                    if mode=='Research':
                        answer=f'{["add","subtract","max","min","multiply","divide","define","other"][int(k)]} · {float(conf.detach()):.3f}'
                    elif conf>.8:answer=calc(q,int(k));tool='Python integer arithmetic'if answer else ''
                    if answer:engine='Core V3 · intent';count=sum(p.numel()for p in gate.parameters())
                if not answer and mode in ('Reference','Synergy'):
                    if not os.environ.get('RX_REFERENCE'):return self.emit(dict(error='No optional local reference configured'))
                    answer,count=ref(q);engine='Local Qwen3';tool='Reference'
                if answer:self.emit(dict(delta=answer))
                else:
                    seq=[1]+encode(prompt(q),abc)
                    if len(seq)>L:return self.emit(dict(error='Prompt exceeds context'))
                    with torch.inference_mode():
                        for _ in range(112):
                            k=int(model(torch.tensor([seq[-L:]]))[0,-1].argmax())
                            if k<4:break
                            if first is None:first=time.perf_counter()-t
                            tokens+=1;seq.append(k);self.emit(dict(delta=next(c for c,i in abc.items()if i==k)))
            self.emit(dict(first=first,chars_per_s=round(tokens/max(.0001,time.perf_counter()-t),2) if tokens else None,engine=engine,parameters=count,tool=tool,seconds=round(time.perf_counter()-t,4),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        except OSError:pass
        except Exception:self.emit(dict(error='Unavailable locally'))
        finally:lock.release()
if __name__=='__main__':
    load();ThreadingHTTPServer(('127.0.0.1',PORT),Handler).serve_forever()

