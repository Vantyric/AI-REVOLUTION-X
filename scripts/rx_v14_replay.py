"""Resume the CPU experiment in RAM. Compare every parameter, AdamW moment and PyTorch RNG. No activation."""
from rx_v14_genesis import *
def replay(seed):
    d=P/f'gen-compact-48-{seed}'
    h=read(P/'HANDOVER/RX-EXPERIMENT-REGISTRY.json')['files']
    for file in [d/'900.pt',d/'1200.pt',d/'recipe.json',Path('scripts/rx_v14_genesis.py')]:
        if sha(file)!=h[str(file)]:raise ValueError('evidence mismatch')
    seedall(seed)
    x,y,_=make(6144,seed,[0,1,2])
    a,b=[torch.load(d/f'{i}.pt',weights_only=True,map_location='cpu') for i in (900,1200)]
    assert a['vocab']==vocab==b['vocab']
    assert digest(x,y,a['plan'])==read(d/'recipe.json')['settings']['data']
    m=Omega('compact',48);opt=torch.optim.AdamW(m.parameters(),lr=.006)
    m.load_state_dict(a['model']);opt.load_state_dict(a['opt']);torch.set_rng_state(a['rng'])
    for i in a['plan'][900:1200]:
        loss=F.cross_entropy(m(x[i],y[i]).flatten(0,1),y[i].flatten())
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True);opt.step()
    assert all(torch.equal(t,b['model'][k]) for k,t in m.state_dict().items())
    assert all(torch.equal(t,b['opt']['state'][i][k]) for i,state in opt.state_dict()['state'].items() for k,t in state.items())
    assert torch.equal(torch.get_rng_state(),b['rng'])
    print('step 900 to 1200 exact',seed)
if __name__=='__main__':
    for s in [2203,2207,2213]:replay(s)
