"""Local UI contracts, no Metal, no training or user data."""
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import convergence_web as web


def test_scope_and_history():
    blank = {"mode": "base", "text": "  مرحباً  "}
    req = web.validate(blank)
    assert req["text"] == "مرحباً" and req["history"] == []
    previous = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    assert web.validate({**blank, "history": previous})["history"] == previous
    with pytest.raises(web.RequestProblem):
        web.validate(dict(blank, history=previous * 3))
    with pytest.raises(web.RequestProblem):
        web.validate(dict(blank, text="x"*6001))


def test_ordinary_chat_never_invokes_training():
    req = web.validate(dict(mode="hybrid", text="طور نفسك في الرياضيات"))
    assert req["action"] == "chat"
    req.update(action="learn")
    with pytest.raises(web.RequestProblem):
        web.validate(req)
    req.update(text="isolated-four-v15", confirm=True)
    assert web.validate(req)["action"] == "learn"


def test_skip_second_learning_request():
    class Used:
        used = True
    with pytest.raises(web.RequestProblem):
        web.tool("learn","isolated-four-v15",Used())


def test_actual_integer_methods():
    assert "352" in web.tool("paths", "(75+13) * 4", None)["text"]
    assert "444" in web.tool("paths", "٣٧ × ١٢", None)["text"]
    assert web.tool("parallel", "\n".join(f"{i}+1" for i in range(10)), None)["text"].endswith("9+1 = 10")
    with pytest.raises(web.RequestProblem):
        web.tool("parallel","3+1",None)
    assert "المطابقة 2" in web.tool("read","6 * 7 | ١٢ ٤٢ ٤٢",None)["text"]


def test_repetition_limit():
    assert web.repetitive([123]*10)
    assert web.repetitive([123,124,125]*7)
    assert not web.repetitive([123,124,125]*2)
    assert not web.repetitive(list(range(130)))

from rx_v15_core import mixed,inventory,candidate,route,evidence
from rx_v15_bank import make,grade

def test_confirm_isolation():
    for lab in ['trial','inventory']:
        r=dict(mode='hybrid',action=lab,text='product 7 8')
        with pytest.raises(web.RequestProblem):web.validate(r)
        with pytest.raises(web.RequestProblem):web.validate(dict(r,confirm=True,path='other'))
        assert web.validate(dict(r,confirm=True))['action']==lab

def test_dispatch():
    assert route('gcd 12 36')['text']=='12'
    assert route('المضاعف المشترك الأصغر للعددين 6 و8')['text']=='24'
    assert route('اشرح لي gcd 12 36') is None
    assert route('ما هو يوم الغد؟') is None
    assert route('project record version')['text']=='1.5'
    assert route('3 / 4') is None

def test_evidence():
    assert 'تعارض' in evidence('نسخة 7: ب\nrev 7: a')
    assert 'ب' in evidence('نسخة 7: ب\nrev 6: a')
    with pytest.raises(ValueError):evidence('missing')
    with pytest.raises(ValueError):mixed(['1 + 1']*9)
    assert mixed(['gcd 5 35','range 8 9 18','sum-even 2 3 4','sort 4 3','reverse 3 4','sum 3 4','min 2 3','max 4 5','lcm 5 8','30*7'])==['5','10','6','[3, 4]','[4, 3]','7','2','5','40','210']

def test_bank():
    rows=[r for i in range(4) for r in make(i)]
    assert len(set(r['family'] for r in rows))==96
    assert len(set(r['text'] for r in rows))==384
    assert all(grade(r,r['y'])[0] for r in rows)

@pytest.mark.skipif(not Path('runtime/v15/skill-isolated-1301/heads.npy').is_file(),reason='local weights')
def test_candidates():
    assert candidate('square-gap 12 19')=='49'
    assert inventory('عندي 72 فقدت 11 استلمت 15')=='76'
    with pytest.raises(ValueError):candidate('parity 32 0')
    with pytest.raises(ValueError):inventory('عندي 10 جديد 4')

