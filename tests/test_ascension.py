import pytest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
pytest.importorskip("torch")
pytest.importorskip("tokenizers")
import ascension_web as web

@pytest.mark.parametrize('extra',[{},dict(confirm=1),dict(confirm=True,history=[dict(role='user',content='q'),dict(role='assistant',content='a')]),dict(confirm=True,path='test.pt')])
def test_prose_consent_and_isolation(extra):
    with pytest.raises(web.RequestProblem):web.validate(dict(mode='lab',text='water',**extra))

def test_modes():
    for m in ('independent','hybrid','tools','base','lab'):
        assert web.validate(dict(mode=m,text='water',confirm=True))['mode']==m
    for name in ('even','high'):
        data=dict(mode='tools',text=name,action='learn')
        assert web.validate(dict(**data,confirm=True))['text']==name
        with pytest.raises(web.RequestProblem):web.validate(data)
    with pytest.raises(web.RequestProblem):web.validate(dict(mode='tools',text='arbitrary',action='learn',confirm=True))

def test_trial_session():
    class State:trial=('other',None,None)
    with pytest.raises(web.RequestProblem):web.tool('trial','38',State(),'here')

def test_live_cancellation_and_pins():
    from rx_v17_queue import Scheduler,Request
    from rx_v17_common import P,sha
    if not (P/'tier2-1701/2048.pt').exists():pytest.skip('Local evidence only')
    assert sha(P/'tier2-1701/2048.pt')==web.PROSE
    s=Scheduler(web.LocalPrime(),2)
    a,b=(Request(s.m,'Explain water.') for _ in range(2))
    s.queue.put(a);s.queue.put(b);a.cancel.set()
    while s.active or not s.queue.empty():s.tick()
    assert a.events.empty() and not a.steps and b.steps
    meta=list(b.events.queue)[-1]['done']
    assert meta['batch']==1 and not meta['reference'] and meta['params']==1092966

def test_local_registry_integrity():
    if not Path('runtime/v14/HANDOVER/RX-EXPERIMENT-REGISTRY.json').exists():
        pytest.skip("Local research registry only")
    assert web.verify_install()['files']['runtime/v14/anchor-latent-2609/512.pt']

def test_isolated_column():
    with pytest.raises(web.RequestProblem):
        web.validate(dict(mode="lab",action="column",text="10+7"))
    with pytest.raises(web.RequestProblem):
        web.tool("column","1"*33+"+7",None,"test")
    if not Path("runtime/v17/column-1701/trace.pt").exists():
        pytest.skip("Local research weights only")
    assert web.tool("column","٩٩٩٩ + ١",None,"test")["text"].startswith("10000 ")
