"""One offline opt-in skill. No conversation text or editable commands reach the worker."""
from rx_v18_common import *
from rx_v17_adapt import learn,examples17,answers,parent
def main(stamp,goal):
    assert stamp.isdecimal() and goal in ('even','high','auto')
    base=parent(2560)
    diagnostic={}
    for task in ['even','high']:
        rows=examples17(task,range(900,930))
        diagnostic[task]=sum(a==r['a']for a,r in zip(answers(base,rows,4),rows))
    if goal=='auto':goal=min(diagnostic,key=diagnostic.get)
    d=P/'interactive'/stamp
    r=learn(d,goal,1801)
    save(d/'diagnostic.json',dict(hits=diagnostic,n=30,chosen=goal,training='synthetic 100..399',git=git(),source=sha(__file__),trainer=sha('scripts/rx_v17_adapt.py')))
    print(json.dumps({k:v for k,v in r.items()if not k.startswith('old')}))
if __name__=='__main__':main(*sys.argv[1:])
