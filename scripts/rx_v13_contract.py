"""Post-hoc interaction test on dev. Fixed short response contract and identical token cap."""
from rx_v13_qwen import *
from rx_v12_infer import generate
if __name__=='__main__':
    root=P/'contract';root.mkdir()
    rows=read(P/'dev.json')
    m,tok=setup()
    generate(m,tok,rows,'short',root/'base.json',48)
    m.freeze();mx.random.seed(1313)
    linear_to_lora_layers(m,4,dict(rank=8,scale=8.,dropout=0.))
    d=P/'q-trace-1313'
    state=read(d/'step-000126.state.json');p=d/state['weights']
    assert sha(p)==state['weights_sha256']
    setp(m,mx.load(str(p)))
    generate(m,tok,rows,'short',root/'trace.json',48)
