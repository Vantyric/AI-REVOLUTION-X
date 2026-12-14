"""Local Genesis Evolution experiment ledger. Writes never replace earlier results."""
import json,hashlib,os,sys,random,shutil,time,resource,subprocess,math,re,statistics,collections,itertools
from pathlib import Path
import numpy as np
from rx_v12_data import sha,read,save
P=Path('runtime/v19')
G=2**30
seeds=[1901,1913,1931]
clock=time.perf_counter
mean=statistics.mean
S=Path('runtime/v17')
V=Path('runtime/v16')
D=V/'lm-prime-176-3-bpe-1601'
def git():return subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
def digest(*arr):
    h=hashlib.sha256()
    for x in arr:h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()
def records(p):return [json.loads(x) for x in p.read_text().splitlines()]
def log(p,row):
    with p.open('a') as f:f.write(json.dumps(row,allow_nan=False,ensure_ascii=False)+'\n')
def limits():
    free=shutil.disk_usage('.').free
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if free<20*G or peak>3*G:raise RuntimeError((free,peak))
    return dict(free=free,peak=peak)
class Run:
    def __init__(self,name,track,seed,**settings):
        self.path=P/name;self.path.mkdir()
        self.info=dict(name=name,track=track,seed=seed,git=git(),file=sys.argv[0],source=sha(sys.argv[0]),settings=settings)
        save(self.path/'recipe.json',self.info)
        self.start=clock()
        self.cpu=time.process_time()
    def finish(self,**stats):
        out=dict(**self.info,seconds=clock()-self.start,cpu_seconds=time.process_time()-self.cpu,**limits(),**stats)
        save(self.path/'result.json',out)
        return out
def launch():
    from revolution_x.resources import snapshot
    def sample():
        v=snapshot()
        v['thermal']=subprocess.check_output(['pmset','-g','therm'],text=True,timeout=6)
        v['disk']=shutil.disk_usage('.').free
        v['pressure']=subprocess.check_output(['memory_pressure','-Q'],text=True,timeout=6).strip()[-66:]
        return v
    name=sys.argv[1]
    path=P/('job-'+name+'.jsonl')
    if path.exists():raise FileExistsError(path)
    args=[sys.executable,'-u','scripts/rx_v19_'+sys.argv[2],*sys.argv[3:]]
    import fcntl
    lock=(P/'compute.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prior=sum(records(f)[-1].get('elapsed',0.) for f in P.glob('job-*.jsonl') if f.stat().st_size)
    if prior>=21600:raise RuntimeError("cycle budget")
    start=clock();h=sample()
    log(path,dict(command=args[2:],git=git(),**h))
    if h['host_available_bytes']<6*G:raise RuntimeError(h)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    proc=subprocess.Popen(args,env=env)
    try:
        while True:
            try:rc=proc.wait(8);break
            except subprocess.TimeoutExpired:pass
            v=sample();log(path,dict(elapsed=clock()-start,**v))
            if (v['disk']<20*G or v['host_available_bytes']<2*G or v['host_swap_used_bytes']>h['host_swap_used_bytes']+2*G
                or clock()-start>min(3600,21600-prior) or re.search(r'(?:Speed_Limit|Scheduler_Limit)\s*=\s*(?!100\b)\d+|(?:Thermal_Level|Performance_Level)\s*=\s*[1-9]',v['thermal'])):
                raise RuntimeError(v)
    finally:
        if proc.poll() is None:proc.terminate();proc.wait(timeout=15)
        log(path,dict(elapsed=clock()-start,rc=proc.returncode,**sample()))
    sys.exit(rc)
if __name__=='__main__':launch()
