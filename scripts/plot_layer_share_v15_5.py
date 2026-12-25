"""One simple figure supporting variable per-layer proportions / global neuron selection in STRIP v15.5.
For the 20% saving target: share of each layer's neurons that would be 1-bit if the same total number of
1-bit neurons were chosen globally by final-round score, against the current fixed share per layer.
Median over the finished 32-round calibration tasks. Reads outputs/.../neuron_map.npz.
Output: docs/reports/figures/layer_share_global_vs_fixed.png
"""
import glob
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parent.parent
RS=Path.home()/'.local/share/fonts/redditsans'
for t in RS.glob('RedditSans-*.ttf'):font_manager.fontManager.addfont(str(t))
if list(RS.glob('RedditSans-*.ttf')):plt.rcParams['font.family']='Reddit Sans'
plt.rcParams.update({'font.size':15,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#888',
                     'xtick.color':'#444','ytick.color':'#444'})
INK='#222';BLUE='#338ced';ORANGE='#f47230';R='0.2'

runs={}
for f in sorted(glob.glob(str(ROOT/f'outputs/stripv15_5_1bit/Qwen3-4B/*/save_{R}/v15_5_1bit_r32_*/neuron_map.npz'))):
    runs.setdefault(Path(f).parts[-4],f)
gf=[];uf=[];swap=[];ratio=[]
for task,f in runs.items():
    z=np.load(f);m=z['lowbit_mask'];s=z['last_round_score'].astype(np.float64);N=int(m.sum())
    g=np.zeros(m.size,bool);g[np.argsort(s,axis=None,kind='stable')[:N]]=True;g=g.reshape(m.shape)
    gf.append(g.mean(1));uf.append(m.mean());swap.append((m&~g).sum()/N);ratio.append(s[m].sum()/s[g].sum())
gf=np.median(gf,0);u=float(np.median(uf));L=np.arange(len(gf))

fig,ax=plt.subplots(figsize=(12,5.8))
ax.bar(L,gf,width=0.8,color=[BLUE if v>=u else '#84b9f3' for v in gf],lw=0,zorder=2)
ax.axhline(u,color=ORANGE,lw=2.4,ls='--',zorder=3)
ax.text(35.6,u+0.025,f'Current: fixed {u:.0%} in every layer',color=ORANGE,ha='right',va='bottom',fontsize=15)
ax.set_xlim(-0.7,35.7);ax.set_ylim(0,1.02);ax.set_xticks(range(0,36,5))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y,_:f'{y:.0%}'))
ax.set_xlabel('Layer',color=INK);ax.set_ylabel('Neurons in 1-bit',color=INK)
ax.grid(axis='y',color='#e7e7e7',lw=0.8,zorder=0)
ax.text(0.97,0.86,f'Same total budget, chosen globally:\n{np.median(swap):.0%} of 1-bit neurons change\n{np.median(ratio):.1f}× lower summed score',
        transform=ax.transAxes,ha='right',va='top',fontsize=14.5,fontweight='bold',color=INK,linespacing=1.4)
fig.suptitle('Layers differ: a global choice gives each layer a very different share',x=0.012,ha='left',fontsize=19,fontweight='bold',color=INK)
fig.text(0.012,0.012,f'Bars: share each layer would get if the same number of 1-bit neurons were picked by score across all layers.\n'
         f'Qwen3-4B, 20% saving, median over {len(runs)} calibration tasks, final-round scores (one-shot counterfactual).',
         fontsize=10.5,color='#666',ha='left')
fig.tight_layout(rect=(0,0.07,1,0.95))
out=ROOT/'docs/reports/figures/layer_share_global_vs_fixed.png';fig.savefig(out,dpi=200);print(out,dict(n=len(runs),u=u))
