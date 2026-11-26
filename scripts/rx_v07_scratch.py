"""A parameter-matched CPU comparison on the same byte-addition token stream."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
import torch.nn.functional as F
from revolution_x.scratch import TinyConfig, batches, build_model, create_data, nll_on_data


class ByteGRU(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.embedding = nn.Embedding(256,width)
        self.gru = nn.GRU(width,width,batch_first=True)
        self.norm = nn.LayerNorm(width)
        nn.init.normal_(self.embedding.weight, std=0.02)

    def forward(self, tokens):
        hidden, _ = self.gru(self.embedding(tokens))
        return F.linear(self.norm(hidden),self.embedding.weight)


def run(output):
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    results=[]
    for seed in (707,708):
        data=create_data(seed,1200)
        for architecture in ('transformer','gru'):
            torch.manual_seed(seed)
            model=build_model(TinyConfig(d_model=48,n_layers=1)) if architecture=='transformer' else ByteGRU()
            optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4)
            stream=torch.Generator().manual_seed(seed+1)
            baseline=nll_on_data(model,data['valid'],64,'cpu',windows=16)
            start=perf_counter()
            for _ in range(180):
                x,y=batches(data['train'],64,8,stream)
                loss=F.cross_entropy(model(x).flatten(0,1),y.flatten())
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                optimizer.step()
            seconds=perf_counter()-start
            outcome={'name':architecture,'seed':seed,'n_parameters':sum(p.numel() for p in model.parameters()),
                     'train_tokens':180*64*8,'seconds':seconds,'initial_validation_nll':baseline,
                     'validation_nll':nll_on_data(model,data['valid'],64,'cpu',windows=16),
                     'test_nll':nll_on_data(model,data['test'],64,'cpu',windows=16)}
            torch.save({'model':model.state_dict(),'seed':seed,'architecture':architecture},
                       output/f'{architecture}-{seed}.pt')
            results.append(outcome)
            print(outcome,flush=True)
    (output/'summary.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    run(p.parse_args().output)
