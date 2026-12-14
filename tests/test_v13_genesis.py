"""Independent, small fixtures. No network, saved models, or held-out content."""
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rx_v12_data import judge
from rx_v13_bank import bank,unique
from rx_v13_discovery import Lab,discover,group,lattice,infer,np

def test_dev_contract_and_isolation():
    dev=bank('dev',4,1301,0)
    assert len(dev)==96 and len({r['family'] for r in dev})==24
    assert all(judge(r,r['answer'])['primary'] for r in dev)
    assert not any(judge(r,'ANSWER: '+r['answer'])['primary'] for r in dev)
    assert all(judge(r,'ANSWER: '+r['answer'])['semantic'] for r in dev)
    used=set()
    for split in (dev,bank('train',60,1306,0),bank('extra',60,1397,0)):
        n=len(used);kept=unique(split,used)
        assert len(used)==n+len(kept)

def test_expression_guard():
    row=next(r for r in bank('dev',1,58,0) if r['domain']=='code')
    for source in ['x**2','x.bit_length()','(x, x)','True','x // 0','sum([x])']:
        assert not judge(row,source)['format']

def test_learned_address_exact_noisy_symbol_ids():
    lab=Lab(4,'sum',162)
    t,_=discover(lab.answer,64,[(0,)])
    tiny,ix=group(t)
    assert len(t)==3 and tiny.shape[1]==10
    w,z=lattice(np.array(lab.alphabet),ix,4)
    assert np.array_equal(t,t[:,np.unique(z,return_index=True)[1]][:,z])
    assert len(np.unique(t[0,:,0]))<len(np.unique(z))

def test_required_two_symbol_witness():
    lab=Lab(2,'delay',15)
    a,_=discover(lab.answer,8,[(0,)])
    b,_=discover(lab.answer,8,[(0,),(0,0)])
    assert (len(a),len(b))==(1,4)
    x=np.array([[0],[1],[0],[5],[0],[1]])
    assert tuple(infer(b,x)[:,0])==lab.answer(tuple(x[:,0]))

def test_even_pivot_underdetermined():
    pytest.importorskip('torch')
    from rx_v13_relations import learn
    assert not learn(np.array([[2]]),np.array([4]))[1]
    ans,known=learn(np.array([[3,2],[2,1]]),np.array([6,7]))
    assert known=={0,1} and list(ans)==[0,7]

def test_same_values_different_grammar():
    pytest.importorskip('torch')
    from rx_v13_order import transform,corpus
    from rx_v13_bridge import parse
    a=corpus(40,104,[2,3]);b=transform(a,'novel','novel')
    assert not a[0].equal(b[0])
    assert all(x.equal(y) for x,y in zip(parse(a),parse(b)))
    assert b[0].equal(corpus(40,104,[2,3],True)[0])

def test_intervention_and_hidden_values():
    pytest.importorskip('torch')
    from rx_v13_feedback import pairs
    x,y,u,v,unknown,flip=pairs(67,180,False,True)
    assert ((u!=v)==(flip&~unknown)).all()
    assert (u[unknown]==4).all()

def test_no_oracle_needed_for_loop():
    torch=pytest.importorskip('torch')
    from rx_v13_allocation import graph,Gate,infer
    data,depth,_,_=graph(67,100,True)
    m=Gate(8)
    a,n=infer(m,data,'exact',0)
    b,_=infer(m,data,'fixed',0)
    assert a.equal(b) and n.equal(depth)

def test_no_invented_affine_consensus():
    pytest.importorskip('torch')
    from rx_v13_orbit import complete,LETTERS
    a=LETTERS
    m=({},set(a),{(a[0],()):a[1]}, {})
    assert complete(m,True)[0][2]==m[2]
    m[2][a[1],()]=a[2]
    out,n=complete(m,False)
    assert n==1 and out[2][a[-1],()]==a[0]
    m[2][a[2],()]=a[1]
    assert complete(m,True)==(m,0)

def test_rank_depends_on_occurrence_order():
    pytest.importorskip('torch')
    from rx_v13_align import dataset,fit,predict
    model=fit(dataset(4000,79,[1],False,True))
    cases=dataset(64,43,[5],True,True)
    assert all(predict(model,x,'rank')==y for x,y in cases)
    assert any(predict(model,x,'cross')!=y for x,y in cases)

def test_crossed_domains_and_raw_token_cover():
    pytest.importorskip('torch')
    from rx_v13_surface import split,render,vocab
    x,y=split(583,90,False)
    a,b=split(629,90,True)
    get=lambda z:{(int(i[4])//4,int(i[5])) for i in z.flatten(0,1)}
    assert len(get(x))==6 and len(get(a))==3 and not get(x)&get(a)
    assert not set(map(tuple,x.reshape(-1,6).tolist()))&set(map(tuple,a.reshape(-1,6).tolist()))
    t=render(a,'fixed',1);u=render(a,'shuffle',1)
    assert t.sort(1).values.equal(u.sort(1).values)
    assert vocab[int(t[0,0])]=='choose' and vocab[int(t[0,2])]=='A'
    assert int(t.max())<len(vocab)

def test_compact_linear_contraction():
    torch=pytest.importorskip('torch')
    from rx_v13_scale import Compact,Factor,render,split
    x=render(split(20,19,False)[0],'shuffle',25)
    small=Compact(12,12)
    dense=Factor(12,False,'real')
    dense.load_state_dict(small.state_dict(),strict=False)
    with torch.no_grad():
        dense.combine.copy_(torch.einsum('ur,vr,rdf->uvdf',small.left.weight,small.right.weight,small.basis))
        assert torch.allclose(small(x),dense(x),atol=1.e-5)
