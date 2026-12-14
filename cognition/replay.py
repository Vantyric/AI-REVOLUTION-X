"""Verify resume equivalence on original public data, never replace weights."""
from train import *
def same(x,y):
    if torch.is_tensor(x):return torch.equal(x,y)
    if isinstance(x,dict):return x.keys()==y.keys() and all(same(x[k],y[k])for k in x)
    return x==y
if __name__=='__main__':
    path=Path(sys.argv[1]);path.mkdir()
    def run(name,n,resume=None):train(path/name,'transformer',176,3,256,1901,n*2048,'answer',resume)
    run('full',4);run('first',2);run('next',4,path/'first/2.pt')
    x,y=[torch.load(path/p/'4.pt',weights_only=True,map_location='cpu')for p in ('full','next')]
    if not same(x,y):raise RuntimeError('state mismatch')
    print('Identical weights, optimizer, RNG, sampler and buffer')
