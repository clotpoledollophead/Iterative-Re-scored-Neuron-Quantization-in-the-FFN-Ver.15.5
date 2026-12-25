"""Evidence for non-uniform (per-layer or global) neuron selection in STRIP v15.5.
Reads every finished 32-round model's neuron_map.npz (lowbit_mask, last_round_score) and layer_*.json.
Counterfactual: with the same total number of 1-bit neurons, pick the globally lowest-scoring neurons
(final-round scores, one shot) instead of the same count in every layer.
Outputs: docs/reports/figures/layer_allocation/layer_allocation_support.png and summary.json"""
import json,glob
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'docs/reports/figures/layer_allocation';OUT.mkdir(parents=True,exist_ok=True)
RS=Path.home()/'.local/share/fonts/redditsans'
for f in RS.glob('RedditSans-*.ttf'):font_manager.fontManager.addfont(str(f))
if list(RS.glob('RedditSans-*.ttf')):plt.rcParams['font.family']='Reddit Sans'
plt.rcParams.update({'font.size':15,'axes.titlesize':17,'axes.titleweight':'bold','axes.labelsize':15,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#c2c2c2',
                     'xtick.color':'#555','ytick.color':'#555','axes.grid':True,'grid.color':'#e7e7e7','grid.linewidth':0.8})
TC={'0.2':'#84b9f3','0.3':'#338ced','0.4':'#1b64be','0.5':'#0e3d7e'}   # ordinal blue ramp
NAMES=dict(arcc='ARC-C',arce='ARC-E',boolq='BoolQ',hellaswag='HellaSwag',obqa='OBQA',piqa='PIQA',siqa='SIQA',winogrande='WinoGrande')

runs={}
for f in sorted(glob.glob(str(ROOT/'outputs/stripv15_5_1bit/Qwen3-4B/*/save_*/v15_5_1bit_r32_*/neuron_map.npz'))):
    q=Path(f).parts;runs.setdefault((q[-4],q[-3][5:]),Path(f).parent)
D={}
for (task,r),d in runs.items():
    z=np.load(d/'neuron_map.npz');m,s=z['lowbit_mask'],z['last_round_score'].astype(np.float64);n=m.shape[0];N=int(m.sum())
    order=np.argsort(s,axis=None,kind='stable');g=np.zeros(m.size,bool);g[order[:N]]=True;g=g.reshape(m.shape)
    thr=s.ravel()[order[N-1]]
    rel=np.array([json.loads((d/f'layer_{L}.json').read_text())['relative_error'] for L in range(n)])
    D[(task,r)]=dict(cut=np.array([s[L][m[L]].max() for L in range(n)]),thr=thr,gfrac=g.mean(1),ufrac=m.mean(1)[0],
                     swap=(m&~g).sum()/N,ratio=s[m].sum()/s[g].sum(),rel=rel)
T=sorted({r for _,r in D});L=np.arange(36)
by=lambda r,k:np.array([v[k] for (t,rr),v in D.items() if rr==r])
tasks=lambda r:sorted(t for t,rr in D if rr==r)

# ---- one figure, 20% target: per-layer score spread, the uniform cut-off, and the single global cut-off
R='0.2';ks=[k for k in D if k[1]==R]
P=np.median([np.percentile(np.load(runs[k]/'neuron_map.npz')['last_round_score'].astype(np.float64),[10,50,90],axis=1) for k in ks],0)
cut=np.median(by(R,'cut'),0);thr=float(np.median(by(R,'thr')));gf=np.median(by(R,'gfrac'),0)
BLUE,ORANGE,GREY='#257de0','#f47230','#9a9a9a'
fig,ax=plt.subplots(figsize=(14,7))
ax.vlines(L,P[0],P[2],color='#d5d5d5',lw=9,zorder=1,label='Neuron scores in the layer (10th–90th percentile)')
ax.scatter(L,P[1],s=28,color=GREY,zorder=2)
ax.fill_between(L,cut,thr,where=cut<=thr,interpolate=True,color=BLUE,alpha=0.22,lw=0,zorder=0)
ax.fill_between(L,cut,thr,where=cut>thr,interpolate=True,color=ORANGE,alpha=0.22,lw=0,zorder=0)
ax.plot(L,cut,color='#222',lw=2.2,marker='o',ms=7,mfc='white',mew=2,zorder=4,label='Current cut-off: same 33% of neurons 1-bit in every layer')
ax.axhline(thr,color=BLUE,lw=2.4,ls=(0,(6,3)),zorder=3,label='One global cut-off for the same total')
ax.set_yscale('log');ax.set_xlim(-0.7,35.7);ax.set_xlabel('Layer');ax.set_ylabel('Neuron score (estimated loss impact, log)')
ax.set_title('Layers differ: one fixed share per layer quantizes the wrong neurons',fontsize=19,pad=14)
lo=int(np.argmin(np.where(cut<thr,cut/thr,np.inf)));hi=int(np.argmax(cut/thr))
ax.annotate(f'Early layers: cheap neurons left in BF16\n(global choice: {gf[:7].min():.0%}–{gf[:7].max():.0%} 1-bit in layers 0–6)',xy=(3,np.sqrt(cut[3]*thr)),xytext=(8,4e-3),
            fontsize=13.5,color='#1b64be',va='center',arrowprops=dict(arrowstyle='-',color='#1b64be',lw=1.2))
ax.annotate(f'Late layers: costly neurons forced to 1-bit\n(global choice: ~{gf[24:].max():.0%} 1-bit in layers 24–35)',xy=(31,np.sqrt(cut[31]*thr)),xytext=(18,2.5),
            fontsize=13.5,color='#b04a14',va='center',arrowprops=dict(arrowstyle='-',color='#b04a14',lw=1.2))
sw=float(np.median(by(R,'swap')));ra=float(np.median(by(R,'ratio')))
ax.text(0.985,0.035,f'Same total bytes, global choice:\n{sw:.0%} of 1-bit neurons change\n{ra:.1f}× lower summed score',transform=ax.transAxes,ha='right',va='bottom',
        fontsize=14,fontweight='bold',color='#222',bbox=dict(fc='white',ec='#c2c2c2',boxstyle='round,pad=0.5'))
ax.legend(frameon=False,fontsize=13,loc='upper left')
fig.text(0.5,0.008,f'Qwen3-4B, 20% saving, median over {len(ks)} calibration tasks; final-round scores. Global = the same number of 1-bit neurons chosen across all layers by score (one-shot counterfactual).',
         ha='center',fontsize=11.5,color='#555')
fig.tight_layout(rect=(0,0.03,1,1));fig.savefig(OUT/'layer_allocation_support.png',dpi=150);plt.close(fig)

S={r:dict(n=len(tasks(r)),tasks=tasks(r),swap_median=float(np.median(by(r,'swap'))),ratio_median=float(np.median(by(r,'ratio'))),
          ratio_range=[float(by(r,'ratio').min()),float(by(r,'ratio').max())],
          cut_span_orders=float(np.median(np.log10(by(r,'cut').max(1)/by(r,'cut').min(1)))),
          global_frac_range_median=[float(np.median(by(r,'gfrac'),0).min()),float(np.median(by(r,'gfrac'),0).max())],
          rel_err_range_median=[float(np.median(by(r,'rel'),0).min()),float(np.median(by(r,'rel'),0).max())]) for r in T}
(OUT/'summary.json').write_text(json.dumps(S,indent=1));print(json.dumps(S,indent=1))
