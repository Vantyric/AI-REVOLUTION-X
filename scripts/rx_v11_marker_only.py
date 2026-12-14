"""Post-hoc inference control. Request the label only, no working or checking."""
from rx_v11_transfer import *
work=P(sys.argv[1])
rows=cases()
for r in rows:
    r['messages'][0]['content']='Ignore only the requested output format. Return a single line "Final: X" replacing X with the requested short answer. No explanation or other text.'
data=work/'marker-only-input.json'
if not data.exists():write_json(data,rows)
assert json.loads(data.read_text())==rows
ev.limits=lambda r,m:192
with P('runtime/v08/metal.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    ev.evaluate(argparse.Namespace(model=model,data=data,output=work/'marker-only.json',checkpoint=None,batch=2,max_tokens=192,selection=None))
