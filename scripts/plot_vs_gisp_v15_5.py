"""One simple figure: 8-task mean accuracy vs compression target for STRIP v15.5 (MLP neurons only)
and the GISP baselines (pruning, 2-bit), with the BF16 model as reference.
STRIP: median over calibration tasks, band = min..max. Reads run status.json files and
docs/reports/baselines/qwen3_4b_baselines.json. Output: docs/reports/figures/accuracy_vs_target_gisp.png
"""
import json
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parent.parent
B=ROOT/'logs/summaries/stripv15_5_1bit/Qwen3-4B';MAIN='v15_5_1bit_r32_qwen3_4b_gpu0_20261221_1803'
TASKS=['arcc','arce','boolq','hellaswag','obqa','piqa','siqa','winogrande']
BASE=json.loads((ROOT/'docs/reports/baselines/qwen3_4b_baselines.json').read_text())
RS=Path.home()/'.local/share/fonts/redditsans'
for t in RS.glob('RedditSans-*.ttf'):font_manager.fontManager.addfont(str(t))
if list(RS.glob('RedditSans-*.ttf')):plt.rcParams['font.family']='Reddit Sans'
plt.rcParams.update({'font.size':15,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#888',
                     'xtick.color':'#444','ytick.color':'#444'})
INK='#222';BLUE='#1b64be';ORANGE='#f47230';GREY='#7a7a7a'

runs=[MAIN]+json.loads((B/MAIN/'audit_combine.json').read_text())['runs']
strip={}
for run in runs:
    f=B/run/'status.json'
    if not f.exists():continue
    for key,row in json.loads(f.read_text())['models'].items():
        ds=row.get('datasets',{})
        if row.get('status')=='complete' and all(t in ds for t in TASKS):
            task,r=key.split('/');strip.setdefault(float(r),{})[task]=np.mean([ds[t]['acc'] for t in TASKS])
X=sorted(strip);S=[np.array(list(strip[x].values())) for x in X]
mean8=lambda a:np.mean([a[t] for t in TASKS])
G={m:(sorted(float(t) for t in v['targets']),[mean8(v['targets'][t]['acc']) for t in sorted(v['targets'],key=float)]) for m,v in BASE['methods'].items()}
bf=mean8(BASE['dense_bf16']['acc'])

fig,ax=plt.subplots(figsize=(10,6))
ax.axhline(bf,color=GREY,lw=1.6,ls=':');ax.text(0.505,bf+0.004,f'BF16 {bf:.2f}',color=GREY,ha='right',va='bottom',fontsize=13.5)
ax.fill_between(X,[s.min() for s in S],[s.max() for s in S],color=BLUE,alpha=0.15,lw=0)
ax.plot(X,[np.median(s) for s in S],color=BLUE,lw=3,marker='o',ms=9,mec='white',mew=2,zorder=4)
gx,gy=G['gisp_pruning'];ax.plot(gx,gy,color=ORANGE,lw=2.4,marker='s',ms=8,mec='white',mew=2,zorder=3)
gx2,gy2=G['gisp_2bit'];ax.plot(gx2,gy2,color=ORANGE,lw=2.4,ls='--',marker='^',ms=9,mec='white',mew=2,zorder=3)
# direct labels at the right end
ax.text(0.508,np.median(S[-1]),'STRIP v15.5\n(MLP only)',color=BLUE,fontsize=14,fontweight='bold',va='center')
ax.text(0.508,gy[-1]-0.012,'GISP pruning',color=ORANGE,fontsize=14,va='center')
ax.text(0.508,gy2[-1]+0.012,'GISP 2-bit',color=ORANGE,fontsize=14,va='center')
ax.axvspan(0.35,0.52,color='#f2f2f2',zorder=0,lw=0)
ax.text(0.36,0.635,'STRIP falls below GISP',color='#555',fontsize=13.5,va='top')
ax.set_xlim(0.18,0.58);ax.set_xticks(X);ax.set_xticklabels([f'{x:.0%}' for x in X])
ax.set_ylim(0.30,0.64);ax.set_xlabel('Compression target',color=INK);ax.set_ylabel('Mean accuracy, 8 tasks',color=INK)
ax.grid(axis='y',color='#e7e7e7',lw=0.8,zorder=0)
fig.suptitle('Compressing only the MLP collapses past 30–40%; GISP degrades gradually',x=0.012,ha='left',fontsize=18,fontweight='bold',color=INK)
n=min(len(s) for s in S)
fig.text(0.012,0.012,f'Qwen3-4B, zero-shot acc. STRIP: median over {n}–{max(len(s) for s in S)} calibration tasks, band = min–max; target = whole-model byte saving.\n'
         'GISP: one model per target, calibrated on a 7-task mix; target = decoder-parameter fraction (pruning zeroes weights, 2-bit saves 15–38% of bytes).',
         fontsize=10.5,color='#666',ha='left')
fig.tight_layout(rect=(0,0.07,1,0.95))
out=ROOT/'docs/reports/figures/accuracy_vs_target_gisp.png';fig.savefig(out,dpi=200)
print(out,{x:(len(s),round(float(np.median(s)),3)) for x,s in zip(X,S)},{m:[round(v,3) for v in G[m][1]] for m in G})
