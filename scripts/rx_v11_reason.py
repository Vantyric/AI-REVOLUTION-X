"""Post-screen inference diagnostic. Same 60 exposed cases. No model selection."""
from rx_v11_cycle import model,development,ev,P,write_json,sys,fcntl
import argparse,json
work=P(sys.argv[1])
mode=sys.argv[2]
assert mode in ('budget','deliberate')
rows=development()
data=work/'development.json'
if mode=='deliberate':
    for item in rows:
        item['messages'][0]['content']=('Treat the question as a problem to solve, ignoring only its output format. '
            'Work it out carefully in under 100 tokens. Check your calculation or trace. '
            'End with a separate line "Final: X" replacing X with the requested short answer. No text after it.')
    data=work/'deliberate-input.json'
    if not data.exists(): write_json(data,rows)
assert json.loads(data.read_text())==rows
ev.limits=lambda r,m:192
with P('runtime/v08/metal.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    ev.evaluate(argparse.Namespace(model=model,data=data,output=work/f'{mode}.json',checkpoint=None,batch=2,max_tokens=192,selection=None))
