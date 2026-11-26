"""Bounded v0.9 Python subset: inert types, small powers and checked list/set mutation."""
import ast
import json
import operator
from pathlib import Path
import re
import subprocess
import sys
import importlib.util
spec=importlib.util.spec_from_file_location('rx_code_legacy',Path(__file__).with_name('rx_v07_code.py'))
legacy=importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)


def safe_method(value,name,*arguments):
    if name=='add' and type(value) is set and len(arguments)==1:
        value.add(arguments[0])
    elif name=='append' and type(value) is list and len(arguments)==1:
        value.append(arguments[0])
    else:raise ValueError('Method outside the bounded subset')
    if len(value)>4096:raise ValueError('Collection bound')


def inert_annotation(node):
    allowed={'int','str','float','bool','list','tuple','set','dict','None','List','Tuple','Set','Dict','Optional'}
    if node is None:return True
    if isinstance(node,ast.Name):return node.id in allowed
    if isinstance(node,ast.Constant):return node.value is None
    if isinstance(node,ast.Subscript):return inert_annotation(node.value) and inert_annotation(node.slice)
    if isinstance(node,ast.Tuple):return all(inert_annotation(item) for item in node.elts)
    return False


class Normalize(ast.NodeTransformer):
    def visit_FunctionDef(self,node):
        for argument in [*node.args.posonlyargs,*node.args.args,*node.args.kwonlyargs]:
            if not inert_annotation(argument.annotation):raise ValueError('Active annotation')
            argument.annotation=None
        if not inert_annotation(node.returns):raise ValueError('Active return annotation')
        node.returns=None
        return self.generic_visit(node)

    def visit_Call(self,node):
        node=self.generic_visit(node)
        if isinstance(node.func,ast.Attribute):
            if node.func.attr not in {'add','append'} or node.keywords:raise ValueError('Unapproved method')
            return ast.copy_location(ast.Call(ast.Name('safemethod',ast.Load()),
                [node.func.value,ast.Constant(node.func.attr),*node.args],[]),node)
        return node


def worker(request):
    original=legacy.validated
    legacy.OPERATORS['Pow']=operator.pow
    legacy.SAFE['safemethod']=safe_method
    legacy.ALLOWED=legacy.ALLOWED+(ast.Pow,ast.keyword)
    def validated(text,name,is_test):
        tree=ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Pow):
                if not isinstance(node.right,ast.Constant) or type(node.right.value) is not int or not 0<=node.right.value<=8:
                    raise ValueError('Power bound')
            if isinstance(node,ast.keyword):
                if node.arg!='reverse' or not isinstance(node.value,ast.Constant) or type(node.value.value) is not bool:
                    raise ValueError('Unsupported keyword')
        tree=ast.fix_missing_locations(Normalize().visit(tree))
        return original(ast.unparse(tree),name,is_test)
    legacy.validated=validated
    legacy.worker(request)


def score(code,name,tests):
    code=code.strip()
    if code.startswith('```') and code.endswith('```'):
        code=re.sub(r'^\x60\x60\x60(?:python)?\s*\n','',code,flags=re.I)[:-3].strip()
    try:
        process=subprocess.run([sys.executable,'-I','-S',str(Path(__file__).resolve()),'--worker'],
            input=json.dumps({'code':code,'name':name,'tests':tests}),text=True,capture_output=True,timeout=.8,env={})
    except subprocess.TimeoutExpired:return False
    return process.returncode==0


if __name__=='__main__' and sys.argv[1:]==['--worker']:worker(json.load(sys.stdin))
