"""Public benchmark code runs inside both bounded AST and macOS OS isolation."""
import json
from pathlib import Path
import re
import subprocess
from rx_v09_os_sandbox import command


def score(code,name,tests):
    code=code.strip()
    if code.startswith('```') and code.endswith('```'):
        code=re.sub(r'^\x60\x60\x60(?:python)?\s*\n','',code,flags=re.I)[:-3].strip()
    try:
        result=subprocess.run(command(Path(__file__).with_name('rx_v09_code.py')),
            input=json.dumps({'code':code,'name':name,'tests':tests}),capture_output=True,text=True,timeout=1.5,env={})
    except subprocess.TimeoutExpired:return False
    return result.returncode==0
