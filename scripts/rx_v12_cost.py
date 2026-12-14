"""Unselected follow-up on exposed development prompts. Paired language × operation."""
from rx_v12_follow import *
def language():
    r=[]
    for x in read(P/'interventions.json'):
        if x['domain']!='iraqi':continue
        a,b=map(int,re.findall(r'\d+',x['prompt']))
        name=x['prompt'].split()[1]
        for dialect,new,old in [('arabic',f'كان لدى {name} {a} قلماً، ثم أعطاه صديقه {b} أقلام إضافية. كم قلماً لديه الآن؟',f'كان لدى {name} {a} قلماً، ثم أعطى صديقه {b} أقلام منها. كم بقي لديه؟'),
             ('iraqi',f'چان عند {name} {a} قلم، وصديقه جابله {b} أقلام زيادة. شكد صار عنده؟',f'چان عند {name} {a} قلم، ونطى لصديقه {b} أقلام منهن. شكد بقى عنده؟')]:
            for op,s,y in [('plus',new,a+b),('minus',old,a-b)]:
                assert y+(b if op=='minus' else -b)==a
                r.append(dict(domain=dialect,family=dialect+op,id=x['id']+dialect+op,answer=str(y),prompt=s+' Integer only. Do not explain.'))
    return r
if __name__=='__main__':
    m,tok=setup()
    dev=read(P/'dev.json')
    prompts=[dict(r,prompt=r['prompt']+(' Return the expression only, no explanation.' if r['domain']=='code' else ' Write one integer only. No explanation.')) for r in dev]
    for split,cases in [('matched',language()),('placed',prompts),('budget',[r for r in dev if r['domain'] in ['planning','math']])]:
        save(P/(split+'.json'),cases)
        for mode in (['direct','short'] if split=='budget' else ['direct']):
            generate(m,tok,cases,mode,P/(split+'-'+mode+'.json'),192 if split=='budget' else 64)
