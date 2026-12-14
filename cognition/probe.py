"""Fixed arithmetic DSL in an isolated Python process. Never execute generated code."""
from server import verified
from skills import *
import subprocess
def score(exprs):
    program="""import ast,sys,json,operator
ops={ast.Add:operator.add,ast.Mult:operator.mul,ast.Sub:operator.sub}
def interpret(n,x):
 if type(n)==ast.Constant and type(n.value)==int and abs(n.value)<100:return n.value
 if type(n)==ast.Name and n.id=='x':return x
 if type(n)==ast.BinOp and type(n.op)in ops:return ops[type(n.op)](interpret(n.left,x),interpret(n.right,x))
 raise ValueError
def ok(i,v):
 try:
  n=ast.parse(v,mode='eval').body
  return all(interpret(n,x)==i*x+1 for x in (-5,0,3,42))
 except Exception:return False
print(sum(ok(i,s)for i,s in enumerate(json.load(sys.stdin),2)))"""
    return int(subprocess.check_output([sys.executable,'-I','-S','-c',program],input=json.dumps(exprs),text=True,timeout=4))
def run():
    c=verified('cognition.pt');m=Model(*c['cfg']);m.load_state_dict(c['weights']);m.eval()
    def gen(q):return reply(m,c['abc'],q,c['cfg'][-1],64)
    assert score(['2*x+1','3*x+1'])==2
    code=gen([f'Return only a Python expression for {i} times x plus one.'for i in range(2,22)])
    results=dict(code=score(code))
    for loc in range(3):
        q=[]
        for i in range(20):
            parts=['We met near the market. '*2,'We walked back slowly. '*2]
            parts.insert(loc,f'My ticket number is {680+i}. ')
            q.append(''.join(parts)+'What was my ticket number?')
        results['slot'+str(loc)]=sum(v==str(680+i)for i,v in enumerate(gen(q)))
    print(json.dumps(results))
if __name__=='__main__':run()
