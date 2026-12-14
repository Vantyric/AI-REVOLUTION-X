from rx_v19_common import *
sys.path.insert(0,'cognition')
from train import train
for seed in seeds[1:]+seeds[:1]:
 n=2560 if seed==1901 else 512
 train(P/f'extended-{seed}','transformer',176,3,256,seed,(5120 if seed==1901 else 2560)*2048,'answer',P/f'long-{seed}/{n}.pt')
