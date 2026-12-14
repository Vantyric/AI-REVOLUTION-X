from rx_v19_common import *
sys.path.insert(0,'cognition')
from train import train
if sys.argv[1]=='data':
 from rx_v18_semantic import examples
 rows=[(r['q'],r['a'])for r in read(V/'corpus/train.json') if r['q'] and r['source']=='original' and r['family'] not in ['add','compare','mult','python']]
 rows += [(r['q'],r['a'])for r in examples()if r['train']]
 rows += [(r['q'],r['a'])for r in read(Path('runtime/v18/data/train.json'))if r['op']<0][:420]
 for i in range(150):
    rows.append((f'User: الرمز {i}. Assistant: حاضر. User: شنو الرمز؟',str(i)))
    rows.append((f'Was the cost {i} or {i+1}? Two conflicting receipts.','Unknown.'))
 dev=[(r['q'],r['a'])for r in examples()if not r['train']][::5]
 assert not set(dev)&set(rows)
 for k,z in [('train',rows),('dev',dev)]:save(Path('cognition')/(k+'.json'),z)
 print(len(rows),len(set(rows)),len(dev))
else:
 for spec in sys.argv[1:]:
    k,w,d,L,s,b,a=spec.split(':')
    train(P/spec.replace(':','-'),k,int(w),int(d),int(L),int(s),int(b)*2048,a)

