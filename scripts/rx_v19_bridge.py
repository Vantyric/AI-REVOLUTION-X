from rx_v19_common import *
sys.path.insert(0,'cognition')
from bridge import run
for s in seeds:run(P/f'bridge-{s}',s)
