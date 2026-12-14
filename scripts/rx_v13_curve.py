"""Post-hoc checkpoint evaluation, never used to tune training."""
from rx_v13_qwen import *
if __name__=='__main__':
    m,tok=setup();m.freeze();mx.random.seed(1313)
    linear_to_lora_layers(m,4,dict(rank=8,scale=8.,dropout=0.))
    out=P/'posthoc';out.mkdir()
    for arm in ['trace','brief']:
        folder=P/f'q-{arm}-1313'
        curves=records(folder/'curve.jsonl')
        for entry in curves[:-1]:
            f=folder/f"step-{entry['steps']:06}.state.json"
            state=read(f);p=folder/state['weights']
            assert sha(p)==state['weights_sha256']
            setp(m,mx.load(str(p)))
            tag=arm+'-'+str(entry['tokens'])
            a=grade(m,tok,read(P/'dev.json'),out/f'{tag}.jsonl')
            log(out/'ledger.jsonl',dict(tag=tag,hash=sha(p),**a,**health()))
