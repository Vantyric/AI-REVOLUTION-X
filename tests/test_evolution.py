"""CPU-only regression tests. No training and no network."""
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
torch=pytest.importorskip('torch')
pytest.importorskip('tokenizers')
import evolution_web as web
from rx_v18_math import infer,load_core,decide,inputs,sha,P,pil,protected,frozen
from rx_v18_perf import step

@pytest.mark.parametrize('act',['describe','locator','cache','prose','learn','trial','column','inventory'])
def test_explicit(act):
    for flag in (None,False,1,'true'):
        with pytest.raises(web.RequestProblem):
            web.validate(dict(text='even',mode='tools',action=act,confirm=flag))

def test_no_implicit_learning():
    for data in [dict(text='auto'),dict(text='free',action='learn'),dict(text='even',action='learn',extra='v')]:
        with pytest.raises(web.RequestProblem):web.validate(dict(data,mode='learning',confirm=True))
    assert web.validate(dict(text='auto',action='learn',mode='learning',confirm=True))['text']=='auto'
    with pytest.raises(web.RequestProblem):
        web.tool("trial","4",type("Bot",(),{"trial":("first",None,None)})(),"other",lambda v:None)

@pytest.fixture(scope='module')
def local():
    if not (P/'core-1801/core.pt').exists():pytest.skip("Local research only")
    return frozen('prime')

def test_raw(local):
    assert web.CORE==sha(P/'core-1801/core.pt')
    a,(table,_)=load_core(1801,local)
    q=[dict(q=t) for t in ['123456 + 654321','شكد ١٢ * ٤','احسب ٢٣ + ٣٧']]
    assert [infer(table,k,r['q'])for k,r in zip(decide(inputs(local,q),a,q),q)]==['777777','48','60']
    assert not infer(table,5,"23 / 0")
    assert not infer(table,4,"99999999999999999999 * 9")
    assert set(decide(inputs(local,protected()),a,protected()))=={6}

def test_kv_and_window(local):
    with torch.inference_mode():
        for q in ["Hello","a "*118]:
            seq=local.prefix(q);kv=[]
            for j in range(18):
                y=step(local,seq,kv)
                x=local(torch.tensor([seq[-128:]]))[0,-1]
                torch.testing.assert_close(x,y,rtol=.0002,atol=.0001)
                seq.append(j+9)

def test_bank(local):
    assert len(pil())==364
    assert sum(bool(r['a']) for r in pil())==340
    assert not {r['q']for r in pil()} & {r['q'] for r in protected()}
