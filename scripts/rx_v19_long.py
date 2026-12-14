from rx_v19_common import *
sys.path.insert(0,'cognition')
from train import train
for seed in seeds:
 train(P/f'long-{seed}','transformer',176,3,256,seed,2048*(2560 if seed==1901 else 512),'answer')

