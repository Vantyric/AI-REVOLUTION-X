"""Check opt-in, data isolation, integrity and direct generation with no reference."""
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
pytest.importorskip('torch')
pytest.importorskip('tokenizers')
import prime_web as web
from rx_v16_transfer import synthetic
from rx_v16_live import LocalPrime

@pytest.mark.parametrize("mode",web.MODES)
def test_prompts_do_not_trigger_learning(mode):
    d=dict(mode=mode,text="product")
    assert web.validate(d)["action"]=="chat"
    with pytest.raises(web.RequestProblem):web.validate(dict(d,session="test"))
    with pytest.raises(web.RequestProblem):web.validate(dict(d,action="learn"))
    with pytest.raises(web.RequestProblem):web.validate(dict(d,action="learn",confirm=True,text="unknown"))

def test_trial_session():
    class Other:
        trial=('other',None,None)
        used=True
    with pytest.raises(web.RequestProblem):web.tool('trial','70 40',Other(),'me')
    with pytest.raises(web.RequestProblem):web.tool('learn','product',Other(),'me')

def test_splits():
    q=[r['q']for s in ('fit','new','shift') for r in synthetic(s)]
    assert len(set(q))==len(q)==2880

@pytest.mark.skipif(not Path('runtime/v16/candidate.json').is_file(),reason='private weights')
def test_independent_no_fallback(monkeypatch):
    e=web.Engine()
    def forbidden():raise AssertionError('reference used')
    monkeypatch.setattr(e,"open_model",forbidden)
    for mode,query,engine in [('independent','اشرح لي القمر.',web.GEN),
                         ('independent','شكد 33 * 88','خارج النطاق'),('tools','gcd 123 9','RX GCD'),
                         ('hybrid','شنو تعرف عن الشمس؟',web.GEN)]:
        events=[]
        e.respond(dict(mode=mode,action='chat',text=query,history=[]),events.append)
        assert events[-1]['done']['engine']==engine and not events[-1]['done']['reference']
        if engine==web.GEN:
            assert len(events)>2 and events[-1]['done']['params']==1092966
    assert not e.info()['loaded']

def test_pin(monkeypatch):
    monkeypatch.setattr('rx_v16_live.sha',lambda f:'bad')
    with pytest.raises(RuntimeError):LocalPrime()
