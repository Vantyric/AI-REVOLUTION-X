"""Control task generalization before increasing Scratch model size."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
import torch
import torch.nn.functional as F
from revolution_x.architecture_lab import build_shared_decoder
from revolution_x.modern_scratch import build_modern_decoder
from revolution_x.research import file_sha256,write_json,git_commit


def data():
    result={'train':[],'validation':[],'test':[]}
    for a in range(100):
        for b in range(a,100):
            digest=hashlib.sha256(f'v09-pair:{a}:{b}'.encode()).hexdigest()
            bucket=int(digest[:8],16)%10
            split='train' if bucket<7 else ('validation' if bucket==7 else 'test')
            result[split].append((a,b))
    return result


def tensors(pairs,answer_only):
    x=torch.zeros(len(pairs),11,dtype=torch.long)
    y=torch.full_like(x,-100)
    tokens=0
    for i,(a,b) in enumerate(pairs):
        prompt=f'{a}+{b}='
        sequence=list((prompt+str(a+b)+'\n').encode())
        x[i,:len(sequence)-1]=torch.tensor(sequence[:-1])
        start=len(prompt)-1 if answer_only else 0
        y[i,start:len(sequence)-1]=torch.tensor(sequence[1+start:])
        tokens+=len(sequence)-1
    return x,y,tokens


def evaluate(model,pairs):
    model.eval();hits=0;rows=[]
    with torch.inference_mode():
        for a,b in pairs:
            prompt=f'{a}+{b}='
            values=list(prompt.encode());output=[]
            for _ in range(4):
                token=int(model(torch.tensor([values]))[0,-1].argmax())
                values.append(token)
                if token==10:break
                output.append(token)
            text=bytes(output).decode('utf-8',errors='replace')
            correct=text==str(a+b);hits+=correct
            rows.append({'a':a,'b':b,'prediction':text,'correct':correct})
    model.train()
    return {'correct':hits,'n':len(pairs),'items':rows}


def main():
    torch.set_num_threads(2)
    output=Path('runtime/v09/scratch');output.mkdir(exist_ok=False)
    splits=data()
    write_json(output/'data.json',splits)
    runs=[]
    for seed in (909,910):
        # Identical sampled token streams for all architectures/objectives.
        generator=torch.Generator().manual_seed(seed)
        plan=torch.randint(len(splits['train']),(1500,32),generator=generator)
        for label,answer_only,modern in [('old-full',False,False),('old-answer',True,False),('modern-answer',True,True)]:
            torch.manual_seed(seed)
            model=build_modern_decoder() if modern else build_shared_decoder(context=16)
            optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
            tick=perf_counter();consumed=0;events=[]
            for step,indices in enumerate(plan,1):
                pairs=[splits['train'][i] for i in indices]
                x,y,count=tensors(pairs,answer_only)
                loss=F.cross_entropy(model(x).flatten(0,1),y.flatten())
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite Scratch loss')
                optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();consumed+=count
                if step in (500,1500):
                    state=output/f'{label}-{seed}-{step}.pt'
                    torch.save({'weights':model.state_dict(),'optimizer':optimizer.state_dict(),'rng':torch.get_rng_state(),
                        'plan':plan,'step':step,'seed':seed,'architecture':label,'answer_only':answer_only},state)
                    validation=evaluate(model,splits['validation'][:100])
                    events.append({'step':step,'loss':float(loss.detach()),'validation_correct':validation['correct'],
                        'validation_n':validation['n'],'seconds':perf_counter()-tick,'checkpoint_sha256':file_sha256(state)})
                    print(label,seed,step,validation['correct'],'/',validation['n'],flush=True)
            test=evaluate(model,splits['test'][:200])
            runs.append({'architecture':label,'seed':seed,'parameters':sum(p.numel() for p in model.parameters()),
                'steps':1500,'sequence_tokens':consumed,'padded_input_tokens':1500*32*11,
                'seconds':perf_counter()-tick,'events':events,'test':test})
    write_json('reports/v09/scratch.json',{'source_commit':git_commit(),'runs':runs,
        'data_sha256':file_sha256(output/'data.json'),'split_sizes':{k:len(v) for k,v in splits.items()},
        'limits':'Held-out canonical unordered pairs. No pretrained weights. Full-token and answer-only objectives supervise different token counts at equal processed inputs. Modern architecture changes multiple established components; no component-level attribution or exact FLOP equality.'})


if __name__=='__main__':main()
