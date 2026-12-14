"""Reopen a private v13 scale checkpoint in memory. Never changes an artifact or optimizer.
Import reopen() in a new experiment. Checks the known local manifest, not third-party provenance.
"""
import argparse
from rx_v13_scale import *
def reopen(name,step=1800):
    reg=read(P/'HANDOVER/RX-CORE-EXPERIMENT-REGISTRY.json')
    if name not in reg['runs'] or not name.startswith('scale-'):raise ValueError('not a scale episode')
    run=reg['runs'][name];folder=P/name
    path=folder/f'{step}.pt';data=folder/'data.npz';cfg=run['settings']
    for p in [path,data,Path(run['file'])]:
        if sha(p)!=reg['files'][str(p)]:raise ValueError('hash mismatch')
    model={'dense':lambda:Factor(12,False,'real'),'compact':lambda:Compact(12,12),'gru':lambda:Surface('gru',76)}[cfg['arm']]()
    state=torch.load(path,weights_only=True,map_location='cpu')
    model.load_state_dict(state['model'])
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=.0001)
    opt.load_state_dict(state['opt'])
    assert state['vocab']==vocab and state['step']==step
    torch.set_rng_state(state['rng'])
    with np.load(data,allow_pickle=False) as f:
        x,y=torch.tensor(f['train']),torch.tensor(f['target'])
        idx=state['plan']
        assert digest(x,y,f['fixed'],f['reverse'],f['shuffle'],f['test'],idx)==cfg['data']
        if step==cfg['steps']:
            with torch.no_grad():
                z=torch.cat([model(t).argmax(-1) for t in torch.tensor(f['shuffle']).split(128)])
                assert int((z.reshape(-1,2)==torch.tensor(f['test'])).all(1).sum())==run['scores']['shuffle']['hits']
    return model,opt,x,y.flatten(),idx[step:]
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name');ap.add_argument('--step',type=int,choices=[450,900,1350,1800],default=1800)
    a=ap.parse_args();model,opt,x,y,remaining=reopen(a.name,a.step)
    print(a.name,'loaded',a.step,'remaining scheduled steps',len(remaining),'parameters',tally(model))
