"""Matched tokens and depth plus a separately reported parameter-matched arm."""
import json
from pathlib import Path
from time import perf_counter
import torch
import torch.nn.functional as F
from revolution_x.architecture_lab import build_shared_decoder
from revolution_x.scratch import batches, create_data, nll_on_data
from revolution_x.research import file_sha256, git_commit, write_json


def main():
    output=Path('runtime/v08/architecture-lab')
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    rows=[]
    for seed in (808,809):
        data=create_data(seed,2400)
        for label,width,shared in [('independent',64,False),('shared-fixed-width',64,True),('shared-matched-parameters',88,True)]:
            torch.manual_seed(seed)
            model=build_shared_decoder(width=width,shared=shared)
            optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4)
            generator=torch.Generator().manual_seed(seed+1)
            initial=nll_on_data(model,data['valid'],64,'cpu',windows=16)
            tick=perf_counter()
            for step in range(240):
                x,y=batches(data['train'],64,8,generator)
                loss=F.cross_entropy(model(x).flatten(0,1),y.flatten())
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                optimizer.step()
            seconds=perf_counter()-tick
            state=output/f'{label}-{seed}.pt'
            torch.save({'weights':model.state_dict(),'width':width,'shared':shared,'depth':2,'seed':seed},state)
            item={'architecture':label,'seed':seed,'width':width,'depth':2,
                'parameters':sum(p.numel() for p in model.parameters()),'optimizer_steps':240,
                'training_tokens':240*64*8,'block_evaluations':240*2,'seconds':seconds,
                'initial_validation_nll':initial,'validation_nll':nll_on_data(model,data['valid'],64,'cpu',windows=16),
                'test_nll':nll_on_data(model,data['test'],64,'cpu',windows=16),
                'checkpoint_sha256':file_sha256(state),'data_sha256':{key:__import__('hashlib').sha256(value).hexdigest() for key,value in data.items()}}
            rows.append(item)
            print(item,flush=True)
    write_json('reports/v08/architecture-lab.json',{'git_commit':git_commit(),'runs':rows,
        'hypothesis':'Sharing the same block twice reduces parameter storage at fixed width and block count.',
        'limits':'Synthetic byte addition language modeling. Width-88 parameter matching changes FLOPs. No general intelligence or architectural novelty claim.'})


if __name__=='__main__':main()
