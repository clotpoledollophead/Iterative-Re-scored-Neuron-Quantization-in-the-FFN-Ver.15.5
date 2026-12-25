"""Whole-model 16→8→4→2 precision-stage scores and readable English figures."""
import csv
import json
from pathlib import Path
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg


def write(rows,root,logdir,version):
    root,logdir=Path(root),Path(logdir)
    root.mkdir(parents=True,exist_ok=True);logdir.mkdir(parents=True,exist_ok=True)
    for name in ('stage_scores.csv','operation_scores.csv'):
        target=root/name;tmp=target.with_suffix('.csv.tmp')
        with tmp.open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        tmp.replace(target)
    target=root/'stage_scores.json';tmp=target.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(rows,indent=2)+'\n');tmp.replace(target)
    original=rows[0]
    stages=[r for r in rows if r['representation']=='svd']
    # Locate names from the original run config instead of assuming directory depth.
    config=json.loads((root/'run_config.json').read_text()) if (root/'run_config.json').exists() else {}
    model=config.get('model_name_or_path','Model').split('/')[-1]
    task=config.get('task_name','reasoning')
    mode=config.get('mode','stripv12')
    lines=['# Whole-model precision-stage evaluation','',version,'',
        'Original dense BF16 is a separate reference. Every SVD stage evaluates the complete original labeled split.',
        'The allocation is fixed from teacher calibration. At stage s, each component uses max(final assigned bits, s). '
        'Components therefore stop at their final precision; an INT4 component passes through 16 and 8 first. '
        'Stage 4 is the final mixed-precision model. INT2 is disabled.', '',
        '| Stage | Representation | INT2 / INT4 / INT8 / BF16 components | Full accuracy (%) | Change from previous (pp) | Change from original (pp) | Samples |',
        '|---|---|---|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['stage']} | {r['representation']} | {r['int2']} / {r['int4']} / {r['int8']} / {r['bf16']} | {100*r['accuracy']:.2f} | {r['delta_pp']:+.2f} | {r['delta_from_original_pp']:+.2f} | {r['samples']} |")
    lines+=['','![Precision-stage accuracy and changes](precision_stage_scores.png)','',
        'CSV/JSON: stage_scores.csv/json. operation_scores.csv is a compatibility copy with the same stage schema. '
        'stage_precision_counts.csv records per-layer/per-projection counts. Each completed stage saves its own predictions. '
        'Across the entire model, BF16, INT8 and INT4 each contain one third of components; each layer has an adaptive share. INT2 is disabled. No storage cap applies.']
    for target in (root/'stage_scores.md',logdir/'stage_scores.md'):
        target.write_text('\n'.join(lines)+'\n')
    fig=Figure(figsize=(12,8));FigureCanvasAgg(fig)
    top,bottom=fig.subplots(2,1)
    x=list(range(len(stages)))
    labels=[str(r['stage_bits']) for r in stages]
    top.plot(x,[100*r['accuracy'] for r in stages],'o-',color='tab:blue',label=f'Complete split, N={original["samples"]:,}')
    top.axhline(100*original['accuracy'],color='black',linestyle='--',label='Original dense BF16 reference')
    for i,r in enumerate(stages):
        top.annotate(f"{100*r['accuracy']:.2f}%",(i,100*r['accuracy']),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9)
    top.set(title=f'{model} | {task.upper()} | {mode.split("_")[-1]} | 16 > 8 > 4',
            xlabel='Completed whole-model precision stage (bits)',ylabel='Complete-split accuracy (%)',xticks=x,xticklabels=labels)
    top.legend(fontsize=9);top.grid(alpha=.25);top.margins(y=.18)
    delta=[r['delta_pp'] for r in stages]
    bottom.bar(x,delta,color=['tab:green' if d>=0 else 'tab:red' for d in delta],label='Change from preceding evaluated state')
    bottom.axhline(0,color='black',linewidth=.8)
    for i,d in enumerate(delta):
        bottom.annotate(f'{d:+.2f}',(i,d),xytext=(0,4 if d>=0 else -4),textcoords='offset points',
                        va='bottom' if d>=0 else 'top',ha='center',fontsize=9)
    bottom.set(xlabel='Completed whole-model precision stage (bits)',ylabel='Accuracy change (percentage points)',xticks=x,xticklabels=labels)
    bottom.legend(fontsize=9);bottom.grid(axis='y',alpha=.2);bottom.margins(y=.25)
    if not stages:top.text(.5,.5,'Waiting for complete SVD-16 evaluation',ha='center',transform=top.transAxes)
    from methods.stripv6.stripv6_runtime import reading_guide
    reading_guide(fig,[
        'X shows whole-model stages 16, 8, 4 in execution order. A point appears only after the entire model is converted and every evaluation example is scored.',
        'Top Y is classification accuracy in percent. Blue circles are actual full-split measurements; the black dashed line is the original dense BF16 model.',
        'Bottom Y is the accuracy change in percentage points: SVD16 minus original dense BF16, then 8 minus 16, 4 minus 8, . Green means increase; red means decrease.',
        'SVD16 retains every component using BF16 factors. Its difference from dense BF16 includes SVD/factor rounding and execution-order effects.',
        'Mixed-precision policy: at stage s, bits = max(final component assignment, s). A component assigned 8 stops at 8; one assigned 4 follows 16 > 8 > 4.',
        'The three variants keep their original allocation formulas. Final allocations are fixed using original teacher guide inputs; test scores never select component bits.',
        'Global BF16/INT8/INT4 shares are one third each. INT2 is disabled. Layer shares are adaptive. Stages downgrade two thirds, then one third of all components. There is no storage cap. Attention and the pretrained LM head stay unchanged; no training or checkpoint saving is performed.'])
    for filename in ('precision_stage_scores.png','cumulative_pruning_accuracy.png'):
        path=logdir/filename;tmp=path.with_name('.'+path.name+'.tmp')
        fig.savefig(tmp,format='png',dpi=160);tmp.replace(path)
