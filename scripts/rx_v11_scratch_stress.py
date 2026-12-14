"""Frozen extrapolation diagnostic and deterministic hard-state decoder."""
import argparse
import json
from itertools import product
from pathlib import Path

import torch
import numpy as np

from revolution_x.research import file_sha256, write_json
from rx_v11_scratch import ROOT, restore

PLAN = {
    "hypothesis":"A correct binary transition truth table can still drift after repeated marginalization. Threshold the learned next-state logits after each step.",
    "design":"Fixed final learned checkpoints. Prefix code 0 or 3 sets state to 0 or 1. Then repeat each length-two pattern from the four carry propagators 1,2,4,7 for 4096 further columns. 32 deliberately adversarial cases. No fitting. Report first wrong output or terminal state across all prefix lengths and accuracy at 32,128,512,2048,4097.",
    "gate":"Hard decoding is an experimental inference option only if transition truth, all chain prefixes and prior mixed32 reach 100% for both table seeds. No language/model improvement claim, no runtime default change.",
    "classification":"Post-primary descriptive inference test. Correlated constructed chains. No population interval.",
}


def decode(logits, codes, hard):
    """Input B x T op-indexed symbols. Returns B x T result bits and next states."""
    probs=torch.as_tensor(logits).sigmoid()
    codes=torch.as_tensor(codes,dtype=torch.long)
    if hard:
        probs=(probs>=.5).float()
    p0=probs[codes]
    delta=probs[codes+8]-p0
    prev=torch.zeros(len(codes),1)
    pairs=[]
    for values,changes in zip(p0.unbind(1),delta.unbind(1)):
        row=values+prev*changes
        pairs.append(row)
        prev=row[:,1:]
    return torch.stack(pairs,1)>=.5


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT)
    parser.add_argument("--prepare",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    out=args.output
    protocol = dict(**PLAN,script_sha256=file_sha256(__file__),summary_sha256=file_sha256(out/"summary.json"))
    if args.prepare:
        write_json(out/"stress-plan.json",protocol)
        return
    assert json.loads((out/"stress-plan.json").read_text())==protocol
    summary=json.loads((out/"summary.json").read_text())
    mixed=json.loads((out/"data.json").read_text())["mixed32"]
    codes=torch.tensor([[p]+[a,b]*2048 for p,a,b in product((0,3),(1,2,4,7),(1,2,4,7))])
    state=(codes[:,:1]==3).expand_as(codes)
    value=(((codes&1)^((codes>>1)&1)).bool() ^ state).clone()
    value[:,0]=False
    # Every post-prefix pair propagates the initial state. Check against integer recurrence.
    for seq,ys,ss in zip(codes.tolist(),value.tolist(),state.tolist()):
        z=0
        for token,y,s in zip(seq,ys,ss):
            a,b=(token>>1)&1,token&1
            r=a-b-z if token>=4 else a+b+z
            z=int(r<0 or r>1)
            assert r%2==y and z==s
    rows=[]
    for run in summary["runs"]:
        if run["arm"]=="stateless":
            continue
        model,_,_=restore(out/run["checkpoint"],summary["data_sha256"])
        logits=model.net(model.bits) if model.arm=="mlp" else model.logits
        for hard in (False,True):
            pairs=decode(logits,codes,hard)
            correct=pairs[:,:,0].eq(value).int().cumprod(1).bool() & pairs[:,:,1].eq(state)
            if not hard:
                assert torch.equal(torch.cat([pairs[:,:,0],pairs[:,-1,1:]],1), model(codes)[0]>=.5)
            x,y=map(torch.tensor,zip(*[(x,y) for x,y,*_ in mixed]))
            evaluated=decode(logits,x,hard)
            passed=torch.cat([evaluated[:,:,0],evaluated[:,-1,1:]],1).eq(y).all(1)
            first_failure=[int(np.flatnonzero(~ok)[0]+1) if not ok.all() else None for ok in correct.numpy()]
            rows.append(dict(seed=run["seed"],arm=model.arm,hard=hard,mixed32=int(passed.sum()),
                             exact={k:int(correct[:,k-1].sum()) for k in (32,128,512,2048,4097)},
                             first_failure_by_case=first_failure,
                             first_failure=min((i for i in first_failure if i is not None),default=None)))
    verified=json.loads((out/"verified.json").read_text())["results"]
    passed=all(r["mixed32"]==512 and r["first_failure"] is None for r in rows if r["hard"] and r["arm"]=="table")
    passed &= all(r["correct_transition_pairs"]==16 for r in verified if r["arm"]=="table")
    write_json(out/"stress.json",dict(rows=rows,passed=passed))
    for r in rows:
        print(r["seed"],r["arm"],r["hard"],r["exact"],r["first_failure"],r["mixed32"])


if __name__=="__main__":
    main()
