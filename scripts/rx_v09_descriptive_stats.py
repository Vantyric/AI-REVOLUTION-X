"""Descriptive public uncertainty and precision throughput from frozen outputs."""
import json
import math
from pathlib import Path
from statistics import median
from revolution_x.research import paired_comparison,write_json

def wilson(k,n):
    z=1.959963984540054;p=k/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [center-half,center+half]
base=json.loads(Path('reports/v09/public-base.json').read_text());nine=json.loads(Path('reports/v09/public-nine.json').read_text())
write_json('reports/v09/public-descriptive-statistics.json',{'paired_9b_minus_base':paired_comparison(base,nine,seed=909),
    'wilson95':{label:{domain:dict(values,ci95=wilson(values['correct'],values['n'])) for domain,values in r['domains'].items()} for label,r in [('base',base),('nine',nine)]},
    'limits':'Tiny supported diagnostic slices. Adaptive source/subset restrictions and pretraining contamination limit generalization. No official benchmark inference.'})
precision=json.loads(Path('reports/v09/native-float32.json').read_text());groups=[]
for lines in sorted({r['lines'] for r in precision['items']}):
    native=[r['full']['decode_tps'] for r in precision['items'] if r['lines']==lines and r['precision']=='native']
    fp=[r['full']['decode_tps'] for r in precision['items'] if r['lines']==lines and r['precision']=='float32']
    cache=[r['cached']['decode_tps'] for r in precision['items'] if r['lines']==lines and r['precision']=='float32']
    groups.append({'ledger_lines':lines,'native_decode_tps_median':median(native),'float32_decode_tps_median':median(fp),'float32_cache_decode_tps_median':median(cache)})
write_json('reports/v09/precision-throughput.json',{'groups':groups,'source_sha256':precision['script_sha256'],
    'limits':'Short outputs; token decode rates exclude prefill/first-token delay. Use end-to-end and setup costs in native-float32.json. Native equivalence failed; no default activation.'})
print('Public paired gain:',paired_comparison(base,nine,seed=909)['gain']);print(groups)
