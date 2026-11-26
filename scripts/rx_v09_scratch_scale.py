"""Conditional near-1M Scratch scaling and exact-tensor reproduction at fixed tokens."""
import json
from pathlib import Path
import resource
import sys
from time import perf_counter
import torch
import torch.nn.functional as F
from revolution_x.architecture_lab import build_shared_decoder
from revolution_x.research import file_sha256,write_json
from rx_v09_scratch import tensors,evaluate


def rss():
    value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform=='darwin' else value*1024)


def main():
    torch.set_num_threads(2)
    audit=json.loads(Path('reports/v09/scratch-full-test.json').read_text())
    qualified=[r for r in audit['runs'] if r['architecture']=='old-answer']
    if not all(r['correct']/r['n']>=.9 for r in qualified):raise RuntimeError('100K task-generalization gate failed')
    source=Path('runtime/v09/scratch/data.json')
    data=json.loads(source.read_text())
    output=Path('runtime/v09/scratch-scale');output.mkdir(exist_ok=False)
    confirmation=data['validation'][100:]
    write_json(output/'confirmation.json',confirmation)
    write_json(output/'protocol.json',{'condition':'Both 100K answer-only seeds exceed 90% on the complete fixed held-out pair set.',
        'sizes':[64,192],'seeds':[909,910],'steps':1500,'batch':32,'learning_rate':.001,
        'processed_input_shape':[32,11],'confirmation':'Every previously unevaluated validation pair after the first 100.',
        'limits':'Parameter and input-token comparison, not equal FLOPs. Existing test is exposed descriptive evidence. New confirmation is not used for tuning. No automatic 5M escalation.'})
    results=[]
    for seed,width in ((909,64),(909,192),(910,192)):
        plan=torch.randint(len(data['train']),(1500,32),generator=torch.Generator().manual_seed(seed))
        torch.manual_seed(seed);model=build_shared_decoder(width=width,context=16)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        tick=perf_counter();tokens=0
        for step,indices in enumerate(plan,1):
            pairs=[data['train'][index] for index in indices]
            x,y,count=tensors(pairs,True);tokens+=count
            loss=F.cross_entropy(model(x).flatten(0,1),y.flatten())
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
            if step in (500,1500):evaluate(model,data['validation'][:100])
        seconds=perf_counter()-tick;peak=rss()
        checkpoint=output/f'width-{width}-{seed}.pt'
        torch.save({'weights':model.state_dict(),'optimizer':optimizer.state_dict(),'rng':torch.get_rng_state(),
            'step':1500,'seed':seed,'width':width,'context':16,'answer_only':True,'plan':plan},checkpoint)
        exact=None
        if width==64:
            reference=torch.load(f'runtime/v09/scratch/old-answer-{seed}-1500.pt',weights_only=True)['weights']
            exact=all(torch.equal(model.state_dict()[key],value) for key,value in reference.items())
            if not exact:raise RuntimeError('Reference tensor reproduction failed')
        result={'width':width,'seed':seed,'parameters':sum(p.numel() for p in model.parameters()),
            'training_sequence_tokens':tokens,'padded_input_tokens':1500*32*11,'training_and_validation_seconds':seconds,
            'peak_process_rss_before_reference_load':peak,'exact_tensor_reproduction':exact,
            'checkpoint_sha256':file_sha256(checkpoint),'confirmation':evaluate(model,confirmation),
            'exposed_test':evaluate(model,data['test'])}
        results.append(result)
        print(width,seed,result['parameters'],'confirmation',result['confirmation']['correct'],'/',len(confirmation),
            'reproduced',exact,'seconds',round(seconds,2),flush=True)
    # Evaluate frozen original small seed 910 on the same fresh confirmation.
    reference=torch.load('runtime/v09/scratch/old-answer-910-1500.pt',weights_only=True)
    model=build_shared_decoder(context=16);model.load_state_dict(reference['weights'])
    results.append({'width':64,'seed':910,'confirmation':evaluate(model,confirmation),'previously_trained':True})
    write_json('reports/v09/scratch-scale.json',{'runs':results,'data_sha256':file_sha256(source),
        'confirmation_sha256':file_sha256(output/'confirmation.json'),
        'limits':'Tiny two-digit addition task. Peak RSS is process-wide and includes the framework; later arms inherit its high-water mark. Larger width uses more arithmetic despite equal tokens. No inference about general reasoning or language.'})


if __name__=='__main__':main()
