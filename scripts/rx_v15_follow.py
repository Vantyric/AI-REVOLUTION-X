"""Post-hoc sensitivity to generation room and independent planning pilot."""
from rx_v15_reference import *
from rx_v15_learn import param,setp,linear_to_lora_layers
if __name__=='__main__':
    m,tok=foundation('4');m.eval()
    run(m,tok,'4-pilot',read(P/'pilot.json'),8,96)
    cases=[dict(id=i,messages=prompt(r[0])) for i,r in enumerate(read(P/'transfer.json'))]
    run(m,tok,'4-room-base',cases,8,192)
    m.freeze();linear_to_lora_layers(m,4,dict(rank=8,scale=8.,dropout=0.));m.eval()
    for arm in ['direct','teacher','repeat']:
        p=P/f'learn-{arm}-1501'
        info=read(p/'result.json')
        if not any(t['step']==24 and not t['lost'] for t in info['curve']):continue
        meta=read(p/'step-000024.state.json')
        file=p/meta['weights'];assert sha(file)==meta['weights_sha256']
        w=mx.load(str(file));assert w.keys()==param(m).keys()
        setp(m,w);run(m,tok,'4-room-'+arm,cases,8,192)
