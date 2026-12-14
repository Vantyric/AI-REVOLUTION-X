"""Bit-exact continuation in memory only from trusted local CPU checkpoints."""
from rx_v12_language import *
def restore(seed):
    root=P/f'lang-pooled-{seed}'
    cfg=read(root/'recipe.json')
    assert cfg['script']==sha('scripts/rx_v12_language.py')
    seedall(seed)
    a=torch.randint(10,(8192,8,3));carry=torch.zeros(8192,dtype=torch.long);cols=[]
    for digits in a.transpose(0,1):
        cols.append(torch.cat([digits,carry[:,None]],1));carry=(digits.sum(1)+carry)//10
    train=torch.cat(cols);assert digest(train)==cfg['data']
    model=Column('pooled')
    opt=torch.optim.AdamW(model.parameters(),lr=.35,weight_decay=.001)
    ids=torch.randint(len(train),(360,256))
    mid,final=[torch.load(root/f'{step}.pt',weights_only=False) for step in [180,360]]
    model.load_state_dict(mid['weights']);opt.load_state_dict(mid['opt'])
    torch.set_rng_state(mid['torch_rng']);np.random.set_state(mid['numpy_rng']);random.setstate(mid['py_rng'])
    for idx in ids[180:]:
        x=train[idx];y,d=target(x);z=model(x)
        loss=F.cross_entropy(z[:,:10],y)+F.cross_entropy(z[:,10:],d)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
        opt.step()
    assert all(torch.equal(t,final['weights'][k]) for k,t in model.state_dict().items())
    assert torch.equal(torch.get_rng_state(),final['torch_rng'])
    for i,state in opt.state_dict()['state'].items():
        assert all(torch.equal(t,final['opt']['state'][i][k]) for k,t in state.items())
    print('180-360 weights, moments and RNG identical',seed)
    return dict(seed=seed,exact=True,start=sha(root/'180.pt'),end=sha(root/'360.pt'))
if __name__=='__main__':save(P/'continuation.json',[restore(s) for s in fit_seeds()[:2]])
