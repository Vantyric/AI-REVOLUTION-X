"""Independent post-run checks. No training, hold-out text or generation."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from revolution_x.research import file_sha256, write_json
from rx_v11_scratch import ROOT, restore


@torch.inference_mode()
def verify(out=ROOT):
    torch.set_num_threads(1)
    summary = json.loads((out/"summary.json").read_text())
    data = json.loads((out/"data.json").read_text())
    digest = file_sha256(out/"data.json")
    assert summary["data_sha256"] == digest
    prompts = [tuple(row[0]) for rows in data.values() for row in rows]
    assert len(set(prompts))==len(prompts)
    assert all(len({i//4 for i in x})==1 for x,*_ in data["train"])
    assert all(len({i//4 for i in x})==2 for x,*_ in data["mixed32"])
    cases = torch.tensor([x for x,*_ in data["mixed32"]])
    truth = torch.tensor([y for _,y,*_ in data["mixed32"]])
    reference = []
    for code in range(16):
        state,sub,a,b = [(code >> k)&1 for k in (3,2,1,0)]
        reference.append([state^a^b, int(state+b+(a^sub)>=2)])
    results = []
    for run in summary["runs"]:
        path=out/run["checkpoint"]
        assert run["checkpoint_sha256"]==file_sha256(path)
        model, _, ck=restore(path,digest)
        assert ck["step"]==run["steps"] and ck["curve"]==run["curve"]
        logits=model.net(model.bits) if model.arm=="mlp" else model.logits
        if len(logits)==8:
            logits=logits.repeat(2,1)
        matched=(logits>=0).eq(torch.tensor(reference))
        predicted=model(cases)[0]>=.5
        assert int(predicted.eq(truth).all(1).sum())==run["scores"]["mixed32"]["correct"]
        ticks=[]
        for _ in range(25):
            t=perf_counter()
            model(cases)[0].ge(.5)
            ticks.append(perf_counter()-t)
        results.append(dict(arm=model.arm,seed=run["seed"],correct_transition_pairs=int(matched.all(1).sum()),
                            correct_value_bits=int(matched[:,0].sum()),correct_state_bits=int(matched[:,1].sum()),
                            batch_median_ms=median(ticks)*1000))
    write_json(out/"verified.json",dict(results=results, unique_sequences=len(prompts),
         notes="Direct one-step score on all 16 Boolean input-state combinations at threshold 0.5. Stateless repeats predictions for both states. Diagnostic after freezing; soft recurrence can accumulate error. Warm median of 25 CPU forward calls on 512 mixed32 sequences."))
    print(results)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT)
    verify(parser.parse_args().output)
