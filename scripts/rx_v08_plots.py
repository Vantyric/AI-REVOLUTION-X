"""Reproducible descriptive figures from the local experiment registry."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','runtime/v08/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def wilson(hits,count):
    z=1.959963984540054
    fraction=hits/count
    denominator=1+z*z/count
    center=(fraction+z*z/(2*count))/denominator
    radius=z*math.sqrt(fraction*(1-fraction)/count+z*z/(4*count*count))/denominator
    return center-radius,center+radius


def main(registry_path,output):
    output.mkdir(parents=True,exist_ok=True)
    registry=json.loads(registry_path.read_text())
    names={'base':'Qwen3 4B','four':'Qwen3.5 4B','nine':'Qwen3.5 9B'}
    colors={'base':'#147A55','four':'#666666','nine':'#285FB5'}
    public=[]
    normalized=[]
    for label,name in names.items():
        report=json.loads(Path(f'reports/v08/public-{label}-rescore.json').read_text())
        size=9 if label=='nine' else 4
        public.append((label,name,report))
        for domain,metric in report['domains'].items():
            accuracy=metric['correct']/metric['n']
            normalized.append({'model':name,'domain':domain,'n':metric['n'],'correct':metric['correct'],
                'accuracy_percent':100*accuracy,'nominal_parameters_b':size,
                'accuracy_percentage_points_per_nominal_b':100*accuracy/size,
                'peak_mlx_gb':report['peak_mlx_bytes']/1e9,
                'accuracy_percentage_points_per_peak_mlx_gb':100*accuracy/(report['peak_mlx_bytes']/1e9),
                'suite_seconds':report['this_session_seconds']})
    with (output/'efficiency.csv').open('x',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(normalized[0]));writer.writeheader();writer.writerows(normalized)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    figure,axes=plt.subplots(1,2,figsize=(11,4.8),sharey=True)
    for label,name,report in public:
        hits=report['domains']['gsm8k']['correct'];count=report['domains']['gsm8k']['n']
        accuracy=100*hits/count;low,high=wilson(hits,count)
        for axis,x in zip(axes,(report['this_session_seconds'],report['peak_mlx_bytes']/1e9)):
            axis.errorbar(x,accuracy,yerr=[[accuracy-100*low],[100*high-accuracy]],
                fmt='o',markersize=8,color=colors[label],capsize=4,label=name)
    axes[0].set_xlabel('156-case suite wall time (seconds)')
    axes[1].set_xlabel('Peak MLX allocator memory (decimal GB)')
    axes[0].set_ylabel('GSM8K slice accuracy (%)')
    axes[0].set_ylim(65,103)
    axes[0].legend(loc='lower left',frameon=False)
    axes[1].legend(loc='lower right',frameon=False)
    for axis in axes:axis.grid(alpha=.2)
    figure.suptitle('Observed quality / resource tradeoff on the local public suite')
    figure.text(.5,.01,'48 GSM8K questions. Wilson 95% intervals. Suite time includes generation and grading.',ha='center',fontsize=9)
    figure.tight_layout(rect=(0,.05,1,.94))
    figure.savefig(output/'public-efficiency.png',dpi=180);figure.savefig(output/'public-efficiency.pdf');plt.close(figure)
    figure,axis=plt.subplots(figsize=(12,5.4))
    baseline=json.loads(Path('reports/v08/base-development.json').read_text())
    baseline_accuracy=100*sum(row['correct'] for row in baseline['items'])/len(baseline['items'])
    axis.axhline(baseline_accuracy,color='#777777',linestyle='--',label='Original foundation')
    for experiment in registry['experiments']:
        values=sorted(experiment['evaluation'],key=lambda item:item['optimizer_step'])
        if not values:continue
        x=[item['training_seconds_at_checkpoint'] for item in values]
        y=[100*sum(domain['correct'] for domain in item['domains'].values())/sum(domain['n'] for domain in item['domains'].values()) for item in values]
        axis.plot(x,y,'o-',label=experiment['experiment_id'].replace('-through-80','').replace('-through-40','').replace('-through-20',''))
    axis.set_xlabel('Run time to completed optimizer step (seconds)')
    axis.set_ylabel('Strict development pass rate (%)')
    axis.set_title('Development outcomes across training arms')
    axis.grid(alpha=.2);axis.legend(fontsize=8,frameon=False,loc='upper left',bbox_to_anchor=(1.01,1))
    figure.text(.5,.01,'88 format-sensitive development cases. Aggregate gains do not override protected-domain regressions.',ha='center',fontsize=9)
    figure.tight_layout(rect=(0,.04,1,1));figure.savefig(output/'training-quality.png',dpi=180);figure.savefig(output/'training-quality.pdf');plt.close(figure)
    print('Wrote resource and development figures',output,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registry',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();main(a.registry,a.output)
