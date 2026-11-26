"""Additional macOS process isolation for public-code benchmark workers."""
import json
from pathlib import Path
import sys


def command(worker):
    executable=Path('/usr/bin/sandbox-exec')
    if sys.platform!='darwin' or not executable.is_file():
        raise RuntimeError('Public code execution requires the macOS sandbox or the separately provisioned container kit')
    worker=Path(worker).resolve();legacy=worker.with_name('rx_v07_code.py')
    allowed=[str(path) for path in (worker,legacy)]
    allowed+=[ '/System/Volumes/Data'+path for path in allowed]
    exemptions=' '.join('(require-not (literal '+json.dumps(path)+'))' for path in allowed)
    denied=[]
    for root in ('/Users','/private','/Volumes','/System/Volumes/Data/Users','/System/Volumes/Data/private','/System/Volumes/Data/Volumes'):
        denied.append('(deny file-read-data (require-all (subpath '+json.dumps(root)+') '+exemptions+'))')
    profile='\n'.join(['(version 1)','(allow default)','(deny network*)','(deny file-write*)',
        '(deny process-fork)','(deny mach-lookup)',*denied])
    return [str(executable),'-p',profile,str(Path(sys.executable).resolve()),'-I','-S',str(worker),'--worker']
