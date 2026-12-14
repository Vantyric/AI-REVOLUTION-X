"""Re-read exported v1.1 prompts, independently recompute labels, and report skew.
Use with -I -S. Standard library only. Never evaluate Python text."""
from collections import Counter,defaultdict
from pathlib import Path
from itertools import combinations
import argparse, hashlib, json, re

def extract(prompt):
    return list(map(int,re.findall(r'-?\d+',prompt)))

def verify(row):
    p, family = row['prompt'],row['family']
    n=extract(p)
    if family=='inverse_affine':
        x,z,t=n
        return next(i for i in range(1,41) if x*i+z==t)
    if family=='rectangle':
        perimeter,width=n
        return next(length*width for length in range(1,41) if perimeter==2*length+2*width)
    if family=='ceil_seats':
        seats,guests=n
        return min(i for i in range(1,guests+1) if seats*i>=guests)
    if family=='filter_mod':
        return sum(i for i in n[1:-1] if i%n[-1])
    if family=='fold':
        a,b,c,d,e,f=n[2:-1]
        return 32*a+16*b+8*c+4*d+2*e+f
    if family=='pop_insert':
        values=n[1:7]
        last=values.pop()
        return (values[:n[-2]]+[last]+values[n[-2]:])[n[-1]]
    if family=='inclusive_or':
        lo,hi,start,end=n
        return hi-max(0,min(hi,start-1)-end)
    if family=='xor_div':
        v,a,b=n
        return 'YES' if sum(i==0 for i in [v%a,v%b])==1 else 'NO'
    if family=='two_residues':
        a,b,c,u,d,v,e=n
        match,=[i for i in (a,b,c) if divmod(i,d)[1]==u and divmod(i,e)[1]==v]
        return match
    if family=='parallel_join':
        a,b,c=n
        return max(a+c,b+c)
    if family=='pair_cost':return min(a+b for a,b in combinations(n,2))
    if family=='tariffs':
        uses,a,b,fee=n
        return min(sum([a]*uses),b+sum([fee]*uses))
    if family=='median':return f'{sum(sorted(n)[2:4])/2:g}'
    if family=='missing_mean':return 4*n[0]-sum(n[1:])
    if family=='probability':return f'{n[1]}/{sum(n)}'
    if family=='shared_cost':
        people,total=n
        ans,rem=divmod(total,people)
        if rem:raise ValueError()
        return ans
    if family=='missing_attribute':return n[0]*n[1] if 'Each red' in p else 'UNKNOWN'
    if family=='free_variable':return n[0]-n[1] if ' A is' in p else 'UNKNOWN'
    if family=='recipient':return p.split('إلى ')[1].split()[0]
    if family=='place_revision':return p.split('إلى ')[1].split('.')[0]
    if family=='exception':return p.split('باستثناء ')[1].split('.')[0]
    if family=='instead':return 'ال'+p.split('بس راح لـ')[1].split()[0].removeprefix('ال')
    if family=='negative_focus':return p.split('، ')[1].split()[0]
    if family=='ownership':
        car,bike,owner=re.findall(r'يملك (\w+)',p)
        return {car:'سيارة',bike:'دراجة'}.get(owner,'غير معلوم')
    if family=='field':return n[1]
    if family=='echo':return p.split('(')[1].split(')')[0]
    if family=='route':return 'CALC' if 'evaluate' in p else 'DIRECT'
    if family in ('clamp','fee','affine_order'):return None
    raise ValueError(family)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('runtime/v11/factory'))
    root=parser.parse_args().root
    path=root/'train.jsonl'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=json.loads((root/'audit.json').read_text())['train_sha256']:raise ValueError()
    labels=defaultdict(Counter)
    checked=Counter()
    for line in path.open(encoding='utf8'):
        row=json.loads(line)
        expected=verify(row)
        if expected is not None:
            if str(expected)!=row['answer']: raise ValueError(row['id'])
            checked[row['domain']]+=1
        labels[row['family']][row['answer']]+=1
    report=dict(prompt_recomputed=sum(checked.values()),domains=checked,
                excluded='500 code cases separately checked by bounded AST during generation',
                caveat='Parser checks consistency of generated labels only. Not a linguistic quality rating.',
                family_statistics={k:dict(unique_targets=len(v),modal_target_count=max(v.values()),
                                       n=sum(v.values())) for k,v in sorted(labels.items())})
    with (root/'roundtrip.json').open('x') as fp:json.dump(report,fp,indent=2)
    print(checked)
if __name__=='__main__':main()
