"""Efficiency table of STRIP v15.5 (memory, compression time, evaluation cost), LaTeX + PNG in the LaTeX font.
Reads every finished 32-round model's compression.json (all GPU runs). Evaluation cost from each model's per-task metrics.json and the BF16 run in outputs/.../bf16_baseline.
Outputs: docs/reports/v15_5_efficiency_table.tex, docs/reports/figures/v15_5_efficiency_table.png"""
import json,glob
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
WIDTH=9728

seen={};before=None
for f in sorted(glob.glob(str(ROOT/'outputs/stripv15_5_1bit/Qwen3-4B/*/save_*/v15_5_1bit_r32_*/compression.json'))):
    c=json.loads(Path(f).read_text());task=Path(f).parts[-4];r=c['settings']['savings']
    before=c['before'];seen.setdefault((task,r),c)          # one entry per target (merged copies are identical)
rows=[]
for r in sorted({r for _,r in seen}):
    cs=[c for (t,s),c in seen.items() if s==r];a=cs[0]['after'];h=np.array([c['seconds']/3600 for c in cs])
    rows.append(dict(saving=r,total=a['total_bytes'],mlp=a['mlp_bytes'],k=cs[0]['layers'][0]['lowbit_count'],
                     mean=h.mean(),lo=h.min(),hi=h.max(),n=len(cs)))
mlp_params=before['mlp_bytes']/2
GB=lambda b:b/1e9
TASKS=['arcc','arce','boolq','hellaswag','obqa','piqa','siqa','winogrande']
# ---- evaluation cost: per task, median over the finished models at a target; BF16 from scripts/eval_bf16_v15_5.py
OUT=ROOT/'outputs/stripv15_5_1bit/Qwen3-4B'
def _m(f):
    m=json.loads(Path(f).read_text());return m if 'evaluation_ms_per_example' in m else None
bf={t:_m(OUT/f'bf16_baseline/{t}/metrics.json') for t in TASKS if (OUT/f'bf16_baseline/{t}/metrics.json').exists()}
bf={t:m for t,m in bf.items() if m}
EVT=[t for t in TASKS if t in bf]          # compare every row on the tasks the BF16 run has finished
ev={}
for f in glob.glob(str(OUT/'*/save_*/v15_5_1bit_r32_*/*/metrics.json')):
    q=Path(f).parts;m=_m(f)
    if m and q[-2] in EVT:ev.setdefault((float(q[-4][5:]),q[-2]),{})[q[-3].split('_save_')[0].split('_')[-1]+q[-5]]=m
def evcells(per_task):   # per_task: task -> list of metrics
    ms=np.mean([np.median([m['evaluation_ms_per_example'] for m in per_task[t]]) for t in EVT])
    pk=max(m['peak_cuda_allocated_bytes'] for t in EVT for m in per_task[t])
    return [f'{GB(pk):.2f}',f'{ms:.0f}']
def cells(total,mlp,k,time):
    return [f'{GB(total):.2f}',f'{total/before["total_bytes"]:.2f}',f'{GB(mlp):.2f}',f'{mlp*8/mlp_params:.1f}',f'{k:,} ({k/WIDTH:.0%})',time]
table=[('BF16 (original)','--',cells(before['total_bytes'],before['mlp_bytes'],0,'--')+(evcells({t:[bf[t]] for t in EVT}) if EVT else ['--','--']))]
for i,x in enumerate(rows):
    r=x['saving'];pt={t:list(ev.get((r,t),{}).values()) for t in EVT}
    e=evcells(pt) if EVT and all(pt.values()) else ['--','--']
    table.append(('STRIP v15.5' if i==0 else '',f"{r:.1f}",cells(x['total'],x['mlp'],x['k'],f"{x['mean']:.1f} ({x['lo']:.1f}--{x['hi']:.1f}), n={x['n']}")+e))
NAMES=dict(arcc='ARC-C',arce='ARC-E',boolq='BoolQ',hellaswag='HellaSwag',obqa='OBQA',piqa='PIQA',siqa='SIQA',winogrande='WinoGrande')
evtasks='all 8 tasks' if len(EVT)==8 else f'the {len(EVT)} tasks the BF16 run has finished so far ('+', '.join(NAMES[t] for t in EVT)+')'
HEAD=['Method','Target','Model (GB)','vs. BF16','MLP (GB)','MLP bits / weight','1-bit neurons / layer','Compression time, h','Eval peak GPU (GB)','Eval ms / example']
NOTE=('Qwen3-4B; sizes are exact stored bytes (GB = $10^9$ bytes) and are the same for every calibration task at a given saving. '
      'MLP bits / weight includes the per-group scales (groups of 64). Compression time is wall-clock for 32 rounds on one GPU: '
      'mean (min--max) over the finished calibration tasks; it depends mostly on the size of the calibration set. '
      f'Evaluation columns use {evtasks}, batch size 4: peak allocated GPU memory is the maximum over those tasks, ms / example is the mean over tasks of the median over calibration models. '
      'The 1-bit weights are unpacked by plain PyTorch code without a fused kernel, so STRIP models evaluate slower than BF16; timings come from shared GPUs with other jobs running and are indicative only.')

# ---- LaTeX
L=[r'\begin{table}[t]',r'\centering',r'\small',r'\begin{tabular}{llrrrrrlrr}',r'\toprule',
   ' & '.join(HEAD).replace('1-bit neurons / layer',r'1-bit neurons / layer').replace('%',r'\%')+r' \\',r'\midrule']
for name,tgt,c in table:
    if name and name!='BF16 (original)':L.append(r'\midrule')
    L.append(' & '.join([name,tgt]+[v.replace('%',r'\%').replace('n=',r'$n{=}$') for v in c])+r' \\')
L+=[r'\bottomrule',r'\end{tabular}',r'\caption{STRIP v15.5 efficiency. '+NOTE+'}',r'\label{tab:v155_efficiency}',r'\end{table}']
(ROOT/'docs/reports/v15_5_efficiency_table.tex').write_text('\n'.join(L)+'\n')

# ---- PNG (booktabs style, Computer Modern)
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
_TTF=Path(matplotlib.get_data_path())/'fonts/ttf'
REG=FontProperties(fname=_TTF/'cmr10.ttf',math_fontfamily='cm');BOLD=FontProperties(fname=_TTF/'cmb10.ttf',math_fontfamily='cm')
DASH='|'   # cmr10 stores the en dash (LaTeX "--") at the code point of '|'
FS=15
xs=[0.008,0.122,0.228,0.290,0.358,0.462,0.590,0.740,0.865,0.990]   # left edges for the first two columns, right edges for the rest
LH=1.15;H=2.4+len(table)*LH+0.25*4+0.5+4.6
fig=plt.figure(figsize=(19,H*0.36));ax=fig.add_axes([0.01,0.01,0.98,0.98]);ax.set_xlim(0,1);ax.set_ylim(H,0);ax.axis('off')
rule=lambda y,lw:ax.plot([0,0.995],[y,y],color='black',lw=lw)
rule(0.3,1.6)
for i,(x,h) in enumerate(zip(xs,HEAD)):ax.text(x,1.3,h,ha='left' if i<2 else 'right',va='center',fontsize=FS,fontproperties=BOLD)
rule(2.2,0.8);y=2.2+LH*0.75
for name,tgt,c in table:
    if name and name!='BF16 (original)':rule(y-LH*0.5,0.8);y+=0.25
    ax.text(xs[0],y,name,ha='left',va='center',fontproperties=REG,fontsize=FS)
    ax.text(xs[1],y,tgt.replace('--',DASH),ha='left',va='center',fontproperties=REG,fontsize=FS)
    for x,v in zip(xs[2:],c):ax.text(x,y,v.replace('--',DASH),ha='right',va='center',fontproperties=REG,fontsize=FS)
    y+=LH
rule(y-LH*0.35,1.6)
note=NOTE.replace('$10^9$','10⁹').replace('--',DASH)
import textwrap
ax.text(0.005,y+0.35,'\n'.join(textwrap.wrap(note.replace('10⁹','1e9'),190)),fontproperties=REG,fontsize=12.5,va='top',linespacing=1.5)
png=ROOT/'docs/reports/figures/v15_5_efficiency_table.png';fig.savefig(png,dpi=160,facecolor='white');print(png)
for name,tgt,c in table:print(name,tgt,c)
