from rx_v19_common import *
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
from rx_v19_eval import challenge,features,calc,torch
from skills import controller
import rx_v15_reference as ref
from rx_v16_refs import verify
import gc
k=sys.argv[1];ref.P=P
job=Run('synergy-'+k,'offline only',1901)
net=controller();net.load_state_dict(torch.load(P/'evaluation/gate-1901.pt',weights_only=True)['weights']);net.eval()
bank=[(q,v)for q,c,v in challenge()if c<6][:60]
t=clock()
conf,idx=net(torch.stack([features(q)for q,v in bank])).softmax(1).max(1)
gate=[calc(q,b)if p>.8 else '' for (q,v),b,p in zip(bank,idx.tolist(),conf.tolist())]
route=clock()-t
t=clock();verify(k);check=clock()-t
t=clock();m,tok=ref.foundation(k);m.eval();ref.mx.eval(m.parameters());load=clock()-t
stats=[]
for mode in ['routed','all']:
    t=clock()
    rows=[dict(id=str(i),messages=[dict(role='system',content='Only return the final number using ASCII digits.'),dict(role='user',content=q)]) for i,(q,v)in enumerate(bank)if mode=='all'or not gate[i]]
    out=ref.run(m,tok,f'comparison-{k}-{mode}',rows,8,24,True)
    gen=clock()-t;t=clock()
    ans=gate.copy()
    for r in out:ans[int(r['id'])]=r['text'].strip()
    hits=sum(a==v for a,(q,v)in zip(ans,bank))
    stats.append(dict(mode=mode,calls=len(rows),hits=hits,n=len(ans),seconds=gen,score_s=clock()-t,peak=ref.mx.get_peak_memory()))
t=clock();del m,tok;gc.collect();ref.mx.synchronize();ref.mx.clear_cache()
job.finish(route=route,check=check,load=load,unload=clock()-t,rows=stats)
