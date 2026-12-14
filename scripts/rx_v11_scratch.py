"""Exact-sequence generalization of learned binary transducers. CPU, no Qwen."""
import argparse
import json
import random
import resource
import shutil
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from revolution_x.research import file_sha256, git_commit, paired_comparison, write_json

SEEDS = (1101, 1102)
ARMS = ("stateless", "table", "mlp", "trace-table")
STEPS, BATCH = 320, 64
ROOT = Path("runtime/v11/scratch")
SOURCE = Path(__file__)
PROTOCOL = dict(
    task="LSB first, start state 0. Each addition column consumes incoming carry, subtraction consumes incoming borrow. Pass outgoing bit unchanged across operation switches. Predict all result bits plus final state.",
    hypothesis="A reusable two-state latent transducer beats stateless learning on longer unseen mixed programs. Compare dense logits to a larger neural parameterization. Diagnose effect of explicit state targets.",
    data="Generated locally, seed 1100. Constant 8-column programs only in train. Dev and all probes disjoint. Primary mixed32, 64 unseen programs x 8 iid operand pairs. Fixed schedules can share semantic effects. No natural language claim.",
    seeds=SEEDS, arms=ARMS, steps=STEPS, batch=BATCH, optimizer="AdamW", lr=.04, weight_decay=0.,
    budget="2 seeds x 4 CPU arms x 320 updates; one thread. Same precomputed index order per seed. Same input lengths, rows and final labels. Trace adds 7 supervised states. FLOPs vary. No tuning or checkpoint selection.",
    controls="XOR with fixed zero final state. Executable arithmetic oracle as ceiling. Stateless learned model has no access to previous state.",
    gate="Primary table vs trained stateless, final step only, both seeds >=95% mixed32 exact, gain >=5pp with positive lower 95% paired program-bootstrap bound, >=95% on pure8 and pure32. Secondary MLP and trace-table descriptive only. No superiority claim over hand-coded oracle.",
    stopping="Nonfinite loss, single-process max RSS > 2 GiB, < 2 GiB free disk, or >120s per arm.",
    method="Independent Bernoulli output and state probabilities per (previous state, operation and operand bits). Recursively marginalize previous state without teacher forcing. Loss is mean marginal bit BCE, not sequence NLL.",
)


def generate():
    rng = random.Random(1100)
    seen = set()
    def make(k, n, mix=False):
        out = []
        programs = sorted(rng.sample(range(1, (1 << k) - 1), n // 8)) if mix else [0, (1 << k)-1]
        for op in programs:
            for _ in range(n // len(programs)):
                while True:
                    a, b = rng.randrange(1 << k), rng.randrange(1 << k)
                    key = (k, op, a, b)
                    if key not in seen:
                        seen.add(key)
                        break
                x, bits, states = [], [], []
                state = 0
                for i in range(k):
                    u, v, sub = (a >> i)&1, (b >> i)&1, (op >> i)&1
                    x.append(4 * sub + 2 * u + v)
                    raw = u - v - state if sub else u + v + state
                    bits.append(raw % 2)
                    state = int(raw < 0 or raw > 1)
                    states.append(state)
                    # Independent truth-table cross-check for outgoing bit and overflow.
                    prev = states[-2] if i else 0
                    assert bits[-1] == (u ^ v ^ prev)
                    assert state == int((1-u if sub else u) + v + prev >= 2)
                if op in (0, (1 << k)-1):
                    true = a-b if op else a+b
                    assert sum(y << j for j,y in enumerate(bits)) == true % (1 << k)
                    assert state == (true < 0 or true >= (1 << k))
                out.append((x, bits + [state], states[:-1], op))
        return out
    return {"train":make(8, 4096), "dev":make(8,256), "pure8":make(8,512),
            "pure32":make(32,512), "mixed8":make(8,512,True), "mixed32":make(32,512,True)}


class Cell(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        if arm == "mlp":
            self.net = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 2))
            self.register_buffer("bits", ((torch.arange(16)[:,None] >> torch.arange(4))&1).float())
        else:
            self.logits = nn.Parameter(torch.zeros(8 if arm=="stateless" else 16,2))

    def forward(self,x):
        probs = (self.net(self.bits) if self.arm=="mlp" else self.logits).sigmoid()
        p0 = probs[x]
        if self.arm=="stateless":
            return torch.cat((p0[:,:,0], p0[:,-1,1:]),1), None
        delta = probs[x+8] - p0
        prev = torch.zeros(len(x),1)
        rows = []
        for initial, change in zip(p0.unbind(1), delta.unbind(1)):
            pair = initial + prev * change
            rows.append(pair)
            prev = pair[:,1:]
        paths = torch.stack(rows,1)
        return torch.cat((paths[:,:,0],prev),1), paths[:,:-1,1]


def objective(model, batch):
    x, y, z, _ = batch
    pred, states = model(x)
    if model.arm == "trace-table":
        return F.binary_cross_entropy(torch.cat((pred,states),1),torch.cat((y,z),1))
    return F.binary_cross_entropy(pred,y)


def fresh(arm, seed):
    torch.manual_seed(seed)
    model = Cell(arm)
    optim = torch.optim.AdamW(model.parameters(),lr=.04,weight_decay=0.)
    plan = torch.randint(4096,(STEPS,BATCH),generator=torch.Generator().manual_seed(seed))
    return model, optim, plan


def save(path, model, optim, plan, step, seed, digest, curve, seconds):
    with path.open("xb") as f:
        torch.save(dict(weights=model.state_dict(), optimizer=optim.state_dict(), rng=torch.get_rng_state(),
                        plan=plan, step=step, arm=model.arm, seed=seed, data_sha256=digest,
                        curve=curve, seconds=seconds, script_sha256=file_sha256(SOURCE)),f)


def restore(path,digest):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj["data_sha256"] != digest or obj["script_sha256"] != file_sha256(SOURCE):
        raise ValueError("Data or code mismatch")
    model, optim, plan = fresh(obj["arm"],obj["seed"])
    assert torch.equal(plan,obj["plan"])
    model.load_state_dict(obj["weights"])
    optim.load_state_dict(obj["optimizer"])
    torch.set_rng_state(obj["rng"])
    return model, optim, obj


@torch.inference_mode()
def evaluate(model, data,digest):
    results = {}
    for split, (x,y,_,ops) in data.items():
        if split in ("train","dev"):
            continue
        tick = time.perf_counter()
        if model == "xor":
            pred = torch.cat((((x&1)^((x>>1)&1)),torch.zeros(len(x),1)),1)
        else:
            pred = model(x)[0] >= .5
        elapsed = time.perf_counter() - tick
        same = pred.eq(y)
        correct = same.all(1).tolist()
        items = [dict(id=i,group=o,domain=split,correct=c) for i,(o,c) in enumerate(zip(ops.tolist(),correct))]
        results[split]=dict(dataset_sha256=digest,correct=sum(correct),n=len(correct),items=items,
                            bit_accuracy=same.float().mean().item(),batch_seconds=elapsed)
    return results


def train(arm,seed,out,data,digest,resume=None):
    model, optim, plan = fresh(arm,seed)
    start = 0
    initial = torch.cat([p.detach().flatten() for p in model.parameters()])
    curve, seconds = [], 0.
    if resume:
        model, optim, ck = restore(resume,digest)
        assert ck["arm"]==arm and ck["seed"]==seed
        start, curve, seconds = ck["step"], ck["curve"], ck["seconds"]
    tick = time.perf_counter()
    for i in range(start,STEPS):
        if i % 40 == 0:
            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > 2**31 or shutil.disk_usage(out).free < 2**31 or time.perf_counter()-tick > 120:
                raise RuntimeError("Resource limit")
        batch = tuple(d[plan[i]] for d in data["train"])
        optim.zero_grad(set_to_none=True)
        loss = objective(model,batch)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite")
        loss.backward()
        optim.step()
        if (i+1) in (1,20,40,80,160,240,320):
            with torch.no_grad():
                dev_output = model(data["dev"][0])[0]
                curve.append(dict(step=i+1, train_bce=loss.item(),
                                  dev_bce=F.binary_cross_entropy(dev_output,data["dev"][1]).item(),
                                  dev_exact=int((dev_output>=.5).eq(data["dev"][1]).all(1).sum())))
        if i+1 in (160,320):
            seconds += time.perf_counter()-tick
            path = out/f"{arm}-{seed}-{i+1}.pt"
            save(path,model,optim,plan,i+1,seed,digest,curve,seconds)
            if i+1 == 160:
                model, optim, ck = restore(path,digest)
                plan = ck["plan"]
            tick = time.perf_counter()
    assert start < STEPS
    delta = torch.cat([p.detach().flatten() for p in model.parameters()])-initial
    results = evaluate(model,data,digest)
    write_json(out/f"{arm}-{seed}.json",results)
    return dict(arm=arm,seed=seed,train_seconds=seconds,parameters=initial.numel(),steps=STEPS,
                visited_examples=plan.numel(),unique_examples=plan.unique().numel(),input_columns=plan.numel()*8,
                target_bits=plan.numel()*(16 if arm=="trace-table" else 9),curve=curve,
                delta_l2=delta.norm().item(),peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                checkpoint=path.name, checkpoint_sha256=file_sha256(path),
                scores={s:{k:v for k,v in r.items() if k not in ("items","dataset_sha256")} for s,r in results.items()}),results


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT)
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--resume",type=Path)
    args=parser.parse_args()
    out=args.output
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True,exist_ok=True)
    if args.prepare:
        write_json(out/"protocol.json",dict(**PROTOCOL,script_sha256=file_sha256(SOURCE),git_head=git_commit()))
        write_json(out/"data.json",generate())
        return
    ref = args.resume.parent if args.resume else out
    protocol=json.loads((ref/"protocol.json").read_text())
    assert protocol["script_sha256"]==file_sha256(SOURCE)
    digest=file_sha256(ref/"data.json")
    rows=json.loads((ref/"data.json").read_text())
    data={k:tuple(torch.tensor(q,dtype=t) for q,t in zip(zip(*v),(torch.long,torch.float,torch.float,torch.long))) for k,v in rows.items()}
    if args.resume:
        _,_,ck=restore(args.resume,digest)
        run,_=train(ck["arm"],ck["seed"],out,data,digest,args.resume)
        expected,_,_=restore(ref/run["checkpoint"],digest)
        actual,_,_=restore(out/run["checkpoint"],digest)
        run["bit_exact_weights"]=all(torch.equal(p,q) for p,q in zip(expected.parameters(),actual.parameters()))
        write_json(out/"resume.json",run)
        assert run["bit_exact_weights"]
        return
    xor=evaluate("xor",data,digest)
    write_json(out/"xor.json",xor)
    summary=dict(protocol=protocol, git_head=git_commit(), torch=str(torch.__version__), data_sha256=digest,
                 xor={s:r["correct"] for s,r in xor.items()}, oracle="Labels checked by independent Boolean arithmetic, untrained deterministic reference.",runs=[],comparisons=[])
    passes=[]
    for seed in SEEDS:
        for arm in ARMS:
            run,results=train(arm,seed,out,data,digest)
            summary["runs"].append(run)
            print(seed,arm,{s:r["correct"] for s,r in results.items()},flush=True)
            if arm=="stateless":
                base=results
                continue
            for split in ("mixed8","mixed32"):
                pair=paired_comparison(base[split],results[split],seed=seed)
                summary["comparisons"].append(dict(seed=seed,arm=arm,reference="stateless",split=split,
                    **{k:v for k,v in pair.items() if k not in ("gained_cases","lost_cases")}))
                if split=="mixed32" and arm=="table":
                    passes.append(pair["gain"]>=.05 and pair["grouped_ci95"][0]>0 and
                                  all(results[s]["correct"]/results[s]["n"]>=.95 for s in ("pure8","pure32","mixed32")))
    summary["passes_specialized_gate"]=all(passes) and len(passes)==len(SEEDS)
    write_json(out/"summary.json",summary)


if __name__=="__main__":
    main()
