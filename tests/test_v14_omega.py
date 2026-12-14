"""CPU-only Omega contracts. No private artifacts required."""
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rx_v14_core import Router,safe_calc,ten,choose,extract
from rx_v14_bank import make,judge
from rx_v14_runtime import OmegaChat
from rx_v14_evidence import score_docs
from rx_v14_laws import hidden,transducer

def test_isolation():
    seen=set()
    for s,n,r,a in [('dev',2,2011,22),('guard',5,2027,3),('train',25,2039,44),('validation',3,2053,71),('teach',7,2063,94)]:
        rows=make(s,n,r,a)
        assert not seen.intersection(x['prompt'] for x in rows)
        seen.update(x['prompt'] for x in rows)
        assert all(judge(x,x['answer'])['primary'] for x in rows)

@pytest.mark.parametrize('s',['1/2','x+1','9**3','open(1)','3//0','1 3','', 'print(2)', '2+2 then explain'])
def test_deny(s):
    assert Router().answer(s) is None

def test_gated():
    r=Router()
    assert r.answer('احسب 127 * 17',allowed=()) is None
    assert r.answer('احسب 127 * 17',allowed=(1,))['text']=='2159'
    assert r.answer('سجل المشروع deadline',allowed=(1,)) is None
    assert extract('شكد ٣ × ٤ ؟')==(1,'3 * 4')
    assert safe_calc('-(2+2)*5//3')=='-7'
    assert safe_calc('8-6+2*3')=='8'

def test_choose_missing_and_batch():
    assert 'غير موجود' in choose('3*5 | 18 22')
    assert ten([f'3+{i}' for i in range(10)])==list(map(str,range(3,13)))
    with pytest.raises(ValueError):ten(['1+2']*9)

def test_one_cycle(monkeypatch):
    monkeypatch.setattr('rx_v14_runtime.learn_once',lambda:dict(approved=False))
    bot=OmegaChat()
    assert bot.command('نفذ دورة تطوير بحثية بشروط أخرى') is None
    assert not bot.command('طور نفسك في الرياضيات')['approved']
    assert 'استُهلكت' in bot.command('تعلم مهارة رياضية جديدة')
    assert bot.command('نفذ عشر مهام بالتزامن ولا تتوقف') is None
    with pytest.raises(ValueError):bot.once('x'*6001)
    with pytest.raises(ValueError):bot.once('hi','other')
    assert not bot.records

def test_rare_evidence():
    rows=['claim 4 v1 auth0 note0']*32
    assert score_docs('3+1',rows,'reduction')[0] is None
    rows[-1]='claim 4 v1 auth1 note31'
    assert score_docs('3+1',rows,'reduction')[0]==4
    assert score_docs('3+1',rows,'select')[0] is None

def test_composition():
    assert hidden(7,11)['hits']==121
    for rows in transducer(27,8)['compose'].values():
        assert [r['hits'] for r in rows[:3]]==[512]*3

def test_odd_fold():
    torch=pytest.importorskip('torch')
    from rx_v14_span import fold,group
    x=torch.rand(3,9,8,8).softmax(-1)
    assert torch.allclose(fold(x),fold(x,True),atol=1e-6)
    a=group(torch.tensor([[12,11,3,20,4,11,0],[13,6,22,17,16,9,17]]))
    assert a[0].tolist()==[[12,11,3,0],[20,4,0,0]]
    assert a[1].tolist()==[[13,6,0,0],[22,17,16,9]]

def test_anchored_syntax_and_extrapolation():
    pytest.importorskip('torch')
    from rx_v14_power import syntax,power,LANG,ix,V,np
    assert syntax('نبدي 3 زيد 1')[-1]=='1'
    for s in ['start 3 add 4','start 2 double 3','start 0 add 1 now','ابدأ 1 add 2']:
        with pytest.raises(ValueError):syntax(s)
    tab=np.zeros((V,8,8),dtype=int)
    for l in LANG:
        for verb in l[1:3]:
            for b in range(1,4):tab[ix[verb],b]=(np.arange(8)+b)%8
    assert power(tab)[0][ix['add'],7,1]==0
    tab[ix['add'],3,0]=0
    with pytest.raises(ValueError):power(tab)
