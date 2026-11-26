"""Fail-closed evaluator for a small pure-Python subset of sanitized MBPP.

Only positional functions and literal test assertions are supported. The isolated
worker evaluates an allowlisted AST and is killed by a parent-side timeout.
"""
import ast
import builtins
import operator
import json
from pathlib import Path
import re
import subprocess
import sys

def bounded_range(*args):
    values = range(*args)
    if len(values) > 256:
        raise ValueError('Range bound')
    return values


SAFE = {name: getattr(builtins,name) for name in
        ('abs','all','any','bool','enumerate','float','int','len','list','max','min',
         'reversed','round','set','sorted','str','sum','tuple','zip')}
SAFE['range'] = bounded_range
OPERATORS = {k:getattr(operator,v) for k,v in
             {'Add':'add','Sub':'sub','Mult':'mul','Div':'truediv','FloorDiv':'floordiv',
              'Mod':'mod','BitAnd':'and_','BitOr':'or_','BitXor':'xor'}.items()}


def bounded_binop(name, left, right):
    if name == 'Mult':
        for seq,count in ((left,right),(right,left)):
            if isinstance(seq,(str,list,tuple,bytes)) and isinstance(count,int) and len(seq)*count>4096:
                raise ValueError('Sequence bound')
    if name == 'Mod' and isinstance(left,(str,bytes)):
        raise ValueError('String formatting is outside this subset')
    out = OPERATORS[name](left,right)
    if isinstance(out,(str,list,tuple,bytes,dict,set)) and len(out)>4096:
        raise ValueError('Collection bound')
    if isinstance(out,int) and out.bit_length()>128:
        raise ValueError('Integer bound')
    return out


class GuardOperations(ast.NodeTransformer):
    def visit_BinOp(self, node):
        self.generic_visit(node)
        return ast.copy_location(ast.Call(ast.Name('_bounded_binop',ast.Load()),
                  [ast.Constant(type(node.op).__name__),node.left,node.right],[]),node)

    def visit_AugAssign(self, node):
        if not isinstance(node.target,ast.Name):
            raise ValueError('Subscript mutation is outside this subset')
        left=ast.copy_location(ast.Name(node.target.id,ast.Load()),node.target)
        replacement=ast.Assign([node.target],self.visit_BinOp(ast.copy_location(
            ast.BinOp(left,node.op,node.value),node)))
        return ast.copy_location(replacement,node)


ALLOWED = tuple(getattr(ast,name) for name in '''
Module FunctionDef arguments arg Return Assign AugAssign Expr If IfExp For Break Continue Pass Assert
Name Load Store Constant List Tuple Dict Set Subscript Slice ListComp SetComp GeneratorExp comprehension BinOp UnaryOp
BoolOp Compare Call Add Sub Mult Div FloorDiv Mod BitAnd BitOr BitXor Not UAdd USub And Or
Eq NotEq Lt LtE Gt GtE In NotIn Is IsNot
'''.split())


def validated(text, name, is_test):
    if len(text)>6000:
        raise ValueError('Code length')
    tree=ast.parse(text)
    if is_test:
        if any(not isinstance(node,ast.Assert) for node in tree.body):
            raise ValueError('Only test assertions are supported')
    else:
        if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef):
            raise ValueError('One function expected')
        function=tree.body[0]
        if (function.name!=name or function.decorator_list or function.returns
                or function.args.defaults or function.args.kw_defaults):
            raise ValueError('Unsupported signature')
    nodes=list(ast.walk(tree))
    if len(nodes)>450:
        raise ValueError('Code complexity')
    for node in nodes:
        if not isinstance(node,ALLOWED):
            raise ValueError('Unsupported node type')
        if isinstance(node,ast.FunctionDef) and node is not tree.body[0]:
            raise ValueError('Nested definitions are disallowed')
        if isinstance(node,(ast.Name,ast.arg)):
            identifier=node.id if isinstance(node,ast.Name) else node.arg
            if identifier.startswith('_'):
                raise ValueError('Private identifiers are disallowed')
        if isinstance(node,ast.Call):
            if not isinstance(node.func,ast.Name) or node.func.id not in (set(SAFE)|{name} if is_test else SAFE):
                raise ValueError('Unsupported call')
        if isinstance(node,ast.Constant):
            value=node.value
            if type(value) in (int,float) and abs(value)>10**6:
                raise ValueError('Large constant')
            if isinstance(value,(str,bytes)) and len(value)>1000:
                raise ValueError('Large constant')
    if sum(isinstance(node,ast.comprehension) for node in nodes)>2:
        raise ValueError('Comprehension bound')
    tree = ast.fix_missing_locations(GuardOperations().visit(tree))
    return compile(tree,'<mbpp-pure>','exec')


def worker(request):
    import resource
    resource.setrlimit(resource.RLIMIT_CPU,(1,1))
    # Prevent unusually large heap allocations; subprocess has no script imports
    # after validation and its AST cannot address files, modules or attributes.
    if sys.platform == 'linux':
        resource.setrlimit(resource.RLIMIT_AS,(192*2**20,192*2**20))
    code=validated(request['code'],request['name'],False)
    tests=validated('\n'.join(request['tests']),request['name'],True)
    context={'__builtins__':SAFE,'_bounded_binop':bounded_binop}
    exec(code,context)
    exec(tests,context)


def score(code,name,tests):
    code=code.strip()
    if code.startswith('```') and code.endswith('```'):
        code=re.sub(r'^\x60\x60\x60(?:python)?\s*\n','',code,flags=re.I)[:-3].strip()
    request=json.dumps(dict(code=code,name=name,tests=tests))
    try:
        process=subprocess.run([sys.executable,'-I','-S',str(Path(__file__).resolve()),'--worker'],
                               input=request, text=True, capture_output=True,timeout=0.8,env={})
    except subprocess.TimeoutExpired:
        return False
    return process.returncode==0


def prepare(source,output):
    import random
    rows=json.loads(source.read_text())
    rows=[r for r in rows if 11<=r['task_id']<=510 and not r['test_imports']]
    random.Random(707).shuffle(rows)
    examples=[]
    for row in rows:
        node=ast.parse(row['code']).body[0]
        if not isinstance(node,ast.FunctionDef) or not score(row['code'],node.name,row['test_list']):
            continue
        key=f"mbpp-pure-{row['task_id']}"
        prompt=f"{row['prompt']} Use the function name {node.name}."
        examples.append(dict(id=key,group=key,domain='mbpp-pure',question=prompt,answer=node.name,
            tests=row['test_list'],messages=[{'role':'system','content':'Return only a complete Python function.'},
                                             {'role':'user','content':prompt}]))
        if len(examples)==24:
            break
    if len(examples)!=24:
        raise RuntimeError(f'Only {len(examples)} supported references found')
    with output.open('x') as file:
        json.dump(examples,file,indent=2)


if __name__=='__main__':
    if sys.argv[1:]==['--worker']:
        worker(json.load(sys.stdin))
    else:
        prepare(Path(sys.argv[1]),Path(sys.argv[2]))
