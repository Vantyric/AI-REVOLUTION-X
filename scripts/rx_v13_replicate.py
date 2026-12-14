"""Exploratory replication of the contract interaction. No new budget, selection or threshold.
Pre-specified independent seed 1663. Same direct monitor and stop policy. Matched 48 for replication.
96-token truncation sensitivity uses original seed and foundation only. Dev remains exploratory.
"""
from rx_v13_qwen import *
from rx_v12_infer import generate
if __name__=='__main__':
    m,tok=setup();root=P/'contract'
    rows=read(P/'dev.json')
    generate(m,tok,rows,'short',root/'base96.json',96)
    m.freeze();mx.random.seed(1663)
    linear_to_lora_layers(m,4,dict(rank=8,scale=8.,dropout=0.))
    init=param(m);mx.eval(init)
    run(m,tok,init,'trace',1663,read(P/'q-base/result.json')['monitor'])
    folder=P/'q-trace-1663';latest=read(folder/'result.json')['curves'][-1]
    if latest['steps'] and not latest['stop']:generate(m,tok,rows,'short',root/'repeat.json',48)
    first=P/'q-trace-1313'
    state=read(first/'step-000126.state.json');p=first/state['weights']
    assert sha(p)==state['weights_sha256']
    setp(m,mx.load(str(p)))
    generate(m,tok,rows,'short',root/'trace96.json',96)
