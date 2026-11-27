"""Publication artifacts from recorded v0.9 measurements, without synthetic scores."""
import os
os.environ.setdefault('MPLCONFIGDIR','runtime/v09/matplotlib')
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('docs/measurements/v09')
def main():
    ledger=json.loads((ROOT/'registry.json').read_text())
    full=json.loads(Path('reports/v09/scratch-full-test.json').read_text())
    scale=json.loads(Path('reports/v09/scratch-scale.json').read_text())
    figure,axes=plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
    points=[]
    for run in ledger['runs']:
        for cp in run['checkpoints']:
            if 'primary_correct' not in cp:continue
            name=run['id'].removeprefix('v09-')+':'+str(cp['step'])
            points.append({'name':name,'seconds':cp['training_seconds'],'accuracy':cp['primary_correct']/cp['primary_n']*100,
                'parameters':run['trainable_parameters'],'nll':run['final_validation_nll']})
            axes[0].scatter(cp['training_seconds'],cp['primary_correct']/cp['primary_n']*100,s=30,label=name)
    axes[0].axhline(74/96*100,color='black',ls='--',label='Unchanged base 74/96')
    axes[0].set(xlabel='Training checkpoint elapsed seconds',ylabel='Primary development correct (%)',title='Qwen LoRA: score vs training time')
    axes[0].legend(fontsize=6.5,ncol=2,loc='lower left',bbox_to_anchor=(.02,.30));axes[0].grid(alpha=.2)
    styles={'old-full':('Full-token CE','#777777'),'old-answer':('Answer-token CE','#19724b'),'modern-answer':('Modern answer CE','#b46d25')}
    for i,(key,(label,color)) in enumerate(styles.items()):
        values=[100*r['correct']/r['n'] for r in full['runs'] if r['architecture']==key]
        axes[1].scatter([i-.07,i+.07],values,label=label,color=color,s=45)
    axes[1].set(xticks=range(3),xticklabels=['Old full','Old answer','RMS/RoPE/GQA'],ylabel='All 1,056 held-out pairs correct (%)',title='Scratch objective / architecture')
    axes[1].grid(axis='y',alpha=.2)
    parameters={r['width']:r['parameters'] for r in scale['runs'] if 'parameters' in r}
    for seed,marker in [(909,'o'),(910,'s')]:
        selected=sorted([r for r in scale['runs'] if r['seed']==seed],key=lambda r:parameters[r['width']])
        axes[2].plot([parameters[r['width']]/1e3 for r in selected],[100*r['confirmation']['correct']/r['confirmation']['n'] for r in selected],marker=marker,label=f'Seed {seed}')
    axes[2].set(xlabel='Parameters (thousands)',ylabel='Fresh 391 pairs correct (%)',title='Scratch scale at fixed training tokens')
    axes[2].legend(fontsize=8);axes[2].grid(alpha=.2)
    figure.suptitle('REVOLUTION-X v0.9 — measured local slices; no accepted Qwen adapter',fontsize=13)
    figure.savefig(ROOT/'quality-compute.png',dpi=180);figure.savefig(ROOT/'quality-compute.pdf')
    with (ROOT/'quality-compute.csv').open('x',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=['name','seconds','accuracy','parameters','nll']);writer.writeheader();writer.writerows(points)
    plt.close(figure)
if __name__=='__main__':main()
