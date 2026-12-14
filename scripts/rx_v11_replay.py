"""Reproduce the last 20 updates in a separate directory, no selection."""
from rx_v11_cycle import *
if __name__=='__main__':
    work=P(sys.argv[1])
    src=work/'all-1111'
    dest=work/'replay-check'
    dest.mkdir(exist_ok=False)
    for f in [*src.glob('step-000020.*'),src/'run-config.json',src/'adapter_config.json']:
        shutil.copyfile(f,dest/f.name)
    cmd=command(work,'all',1111)
    cmd[cmd.index('--output')+1]=str(dest)
    subprocess.run(cmd+['--resume',str(dest/'step-000020.state.json')],check=True)
    def result(p):return json.loads((p/'experiment-through-000040.json').read_text())
    a,b=result(src),result(dest)
    assert b['resumed_from_step']==20
    exact=a['final_adapter_sha256']==b['final_adapter_sha256']
    out=dict(tensor_hashes_equal=exact,count=len(a['final_adapter_sha256']),nll_delta=b['final_validation_nll']-a['final_validation_nll'],
             seconds=b['wall_seconds'],peak=b['peak_mlx_bytes'],checkpoint=b['checkpoint_sha256'],start=20,end=40)
    write_json(dest/'decision.json',out)
    print(exact,out['nll_delta'])
