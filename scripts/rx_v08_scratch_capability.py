"""Evaluate exact generated addition answers, independently of language-model NLL."""
import json
from pathlib import Path
import torch
from revolution_x.architecture_lab import build_shared_decoder
from revolution_x.scratch import create_data
from revolution_x.research import write_json,file_sha256


def main():
    torch.set_num_threads(2)
    reports=[]
    for checkpoint in sorted(Path('runtime/v08/architecture-lab').glob('*.pt')):
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        model=build_shared_decoder(width=state['width'],shared=state['shared'],depth=state['depth'])
        model.load_state_dict(state['weights']);model.eval()
        data=create_data(state['seed'],2400)
        prefix='\n'.join(data['train'].decode().splitlines()[:3])+'\n'
        items=[]
        with torch.inference_mode():
            for index,line in enumerate(data['test'].decode().splitlines()[:100]):
                problem,answer=line.split('=')
                tokens=list((prefix+problem+'=').encode())
                generated=[]
                for _ in range(6):
                    next_token=int(model(torch.tensor([tokens[-64:]]))[0,-1].argmax())
                    tokens.append(next_token)
                    if next_token==10:break
                    generated.append(next_token)
                predicted=bytes(generated).decode('utf-8',errors='replace').strip()
                items.append({'id':f'{state["seed"]}-{index}','problem':problem,'answer':answer,
                              'prediction':predicted,'correct':predicted==answer})
        reports.append({'checkpoint':checkpoint.name,'sha256':file_sha256(checkpoint),
                        'correct':sum(row['correct'] for row in items),'n':len(items),'items':items})
    write_json('reports/v08/scratch-capability.json',{'runs':reports,
        'protocol':'Greedy 6-byte continuation after three training examples. 100 unseen operand pairs per seed.',
        'limits':'Small synthetic addition. Exact generation is distinct from held-out token NLL.'})
    print([(row['checkpoint'],row['correct'],row['n']) for row in reports],flush=True)


if __name__=='__main__':main()
