"""Small declared MATH-integer and sandbox-supported HumanEval diagnostic slices."""
import ast
from collections import defaultdict
import gzip
import json
from pathlib import Path
import random
import re
from revolution_x.research import file_sha256,read_jsonl,write_json
from rx_v09_public_code import score


class Candidate(ast.NodeTransformer):
    def __init__(self,name):self.name=name
    def visit_Name(self,node):
        if node.id=='candidate':return ast.copy_location(ast.Name(self.name,node.ctx),node)
        return node


def main():
    root=Path('runtime/v09/public-corpora');rng=random.Random(909)
    maths=read_jsonl(root/'math500-test.jsonl');by_subject=defaultdict(list)
    for row in maths:
        if re.fullmatch(r'-?\d+',row['answer'].strip()):by_subject[row['subject']].append(row)
    result=[]
    for subject,pool in sorted(by_subject.items()):
        rng.shuffle(pool)
        for row in pool[:2]:
            key='math500-'+row['unique_id']
            result.append({'id':key,'group':subject,'domain':'math500-integer-slice','question':row['problem'],
                'answer':row['answer'].strip(),'scorer':'number','level':row['level'],
                'messages':[{'role':'system','content':'Solve the mathematics problem. End with Final: and the integer answer on a separate line.'},
                            {'role':'user','content':row['problem']}]})
    source=[json.loads(line) for line in gzip.decompress((root/'humaneval.jsonl.gz').read_bytes()).decode().split('\n') if line]
    rng.shuffle(source);accepted=[];rejected=[]
    for row in source:
        try:
            tree=ast.parse(row['test']);check=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='check')
            if not check.body or any(not isinstance(n,ast.Assert) for n in check.body):raise ValueError('test body outside supported assertion subset')
            tests=[ast.unparse(Candidate(row['entry_point']).visit(n)) for n in check.body]
            full=ast.parse(row['prompt']+row['canonical_solution'])
            function=next(n for n in full.body if isinstance(n,ast.FunctionDef) and n.name==row['entry_point'])
            reference=ast.unparse(function)
            if not score(reference,row['entry_point'],tests):raise ValueError('reference not supported or failed assertions')
        except (ValueError,StopIteration,SyntaxError) as error:
            rejected.append({'id':row['task_id'],'reason':str(error)});continue
        question='Complete the function below. Return the full function only, with no imports or examples.\n'+row['prompt']
        key='humaneval-'+row['task_id']
        accepted.append({'id':key,'group':key,'domain':'humaneval-supported-slice','question':question,
            'answer':row['entry_point'],'scorer':'code','tests':tests,'reference':reference,
            'messages':[{'role':'system','content':'Return only a complete pure Python function. No imports or Final markers.'},
                        {'role':'user','content':question}]})
        if len(accepted)==12:break
    if len(accepted)!=12:raise RuntimeError('Insufficient sandbox-compatible HumanEval tasks')
    result+=accepted
    write_json('runtime/v09/public-suite.json',result)
    write_json('reports/v09/public-suite-manifest.json',{'case_count':len(result),'math_integer_cases':len(result)-len(accepted),
        'humaneval_cases':len(accepted),'selection_seed':909,'dataset_sha256':file_sha256(Path('runtime/v09/public-suite.json')),
        'sources':json.loads((root/'sources.json').read_text()),'rejections':rejected,'no_training_use':True,
        'limits':'Diagnostic public slices, not official benchmark scores. MATH retains integer targets and samples two per subject. HumanEval requires direct assertion tests and reference acceptance in the restricted AST plus OS sandbox. Prompt requests full functions instead of official completions. Upstream pretraining contamination is possible.'})
    print('Public diagnostic cases',len(result),'HumanEval',len(accepted),flush=True)


if __name__=='__main__':main()
