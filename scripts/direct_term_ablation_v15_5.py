"""Is the answer-gradient term D of the v15.5 score inert?  Offline replay, no GPU.
score = B + H*S + D  (methods/stripv15_1/deu.py: B = E||dy||^2, D = E[(g_hat . dy)^2], g_hat = unit answer gradient, H = 2560).
If dy has no preferred alignment with g_hat, E[(g_hat . dy)^2] = E||dy||^2 / H, i.e. D/B ~ 1/H.
For every saved round (current_importance.pt + uniform_count_selection.npz) this script
  1. checks that re-ranking the round's BF16 candidates with the full score reproduces the stored order,
  2. re-ranks them with B + H*S (D removed) and counts neurons whose 1-bit assignment would change,
  3. histograms D/B over all neurons.
Outputs: docs/reports/figures/direct_term_ablation.png, logs/summaries/stripv15_5_1bit/direct_term_ablation.json"""
import json,glob
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parent.parent;H=2560
import sys
BINS=np.linspace(-9,0,181)
out=ROOT/'logs/summaries/stripv15_5_1bit/direct_term_ablation.json'
if '--plot' in sys.argv:   # redraw from the saved summary
    R=json.loads(out.read_text());hist=np.array(R['hist_log10_D_over_B'])
else:
    hist=np.zeros(len(BINS)-1);rows=[];dsh=[];med=[]
    files=sorted(glob.glob(str(ROOT/'npz_artifacts/stripv15_5_1bit/Qwen3-4B/v15_5_1bit_r32_*/*/save_*/round_*/current_importance.pt')))
    for f in files:
        f=Path(f);sel=f.parent/'uniform_count_selection.npz';cm=f.parent/'commit.json'
        if not sel.exists() or not cm.exists():continue
        d=torch.load(f,weights_only=False)['scores'];z=np.load(sel);count=json.loads(cm.read_text())['uniform_count']
        changed=added=0;repro=True;ratios=[]
        for i,L in enumerate(d):
            B=L['base'].double().numpy();S=H*L['spectral'].double().numpy();D=L['direct'].double().numpy();s=L['score'].double().numpy()
            order=z[f'layer_{i}_remaining_order'];n=count-(len(s)-len(order))
            full=order[np.lexsort((order,s[order]))][:n]
            repro&=np.array_equal(np.sort(full),np.sort(order[:n]))
            nod=order[np.lexsort((order,(B+S)[order]))][:n]
            changed+=n-len(np.intersect1d(full,nod));added+=n
            r=D[B>0]/B[B>0];ratios.append(r);dsh.append(D.sum()/s.sum())
        r=np.concatenate(ratios);hist+=np.histogram(np.log10(np.clip(r,1e-12,None)),BINS)[0];med.append(np.median(r))
        q=f.parts;rows.append(dict(run=q[-5],task=q[-4],saving=q[-3][5:],round=int(q[-2][6:]),added=int(added),changed=int(changed),reproduced=bool(repro),median_D_over_B=float(np.median(r))))
    R=dict(rounds=len(rows),models=len({(x['run'],x['task'],x['saving']) for x in rows}),all_reproduced=all(x['reproduced'] for x in rows),
           added_total=sum(x['added'] for x in rows),changed_total=sum(x['changed'] for x in rows),
           rounds_with_zero_change=sum(x['changed']==0 for x in rows),max_changed_in_a_round=max(x['changed'] for x in rows),
           median_D_over_B=float(np.median(med)),one_over_H=1/H,D_share_of_score_median=float(np.median(dsh)),D_share_of_score_max=float(np.max(dsh)),rows=rows)
    R['hist_log10_D_over_B']=hist.tolist();R['hist_bins']=BINS.tolist();out.write_text(json.dumps(R,indent=1))
    
print({k:v for k,v in R.items() if k not in ('rows','hist_log10_D_over_B','hist_bins')})

# ---- one slide figure, three analytic panels
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib import font_manager,ticker
RS=Path.home()/'.local/share/fonts/redditsans'
for t in RS.glob('RedditSans-*.ttf'):font_manager.fontManager.addfont(str(t))
if list(RS.glob('RedditSans-*.ttf')):plt.rcParams['font.family']='Reddit Sans'
plt.rcParams.update({'font.size':14,'axes.titlesize':15,'axes.titleweight':'bold','axes.titlelocation':'left','axes.labelsize':14,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#c2c2c2','xtick.color':'#555','ytick.color':'#555',
                     'axes.grid':True,'grid.color':'#e7e7e7','grid.linewidth':0.8,'axes.axisbelow':True})
TC={'0.2':'#84b9f3','0.3':'#338ced','0.4':'#1b64be','0.5':'#0e3d7e'};REF='#f47230';INK='#222'
rows=R['rows'];nr=R['rounds'];perround=R['added_total']/nr
fig,(a1,a2,a3)=plt.subplots(1,3,figsize=(18,6.0),gridspec_kw=dict(width_ratios=[1.15,1,1.15]))

# A. distribution of D/B over every neuron-round
c=(BINS[:-1]+BINS[1:])/2;w=BINS[1]-BINS[0];dens=hist/hist.sum()/w
a1.fill_between(10**c,dens,step='mid',color=TC['0.3'],alpha=0.35,lw=0);a1.step(10**c,dens,where='mid',color=TC['0.4'],lw=1.6)
a1.axvline(1/H,color=REF,lw=2.2,ls=(0,(6,3)),label=f'1/H = {1/H:.2e}')
a1.axvline(R['median_D_over_B'],color=INK,lw=1.4,label=f'median = {R["median_D_over_B"]:.2e}')
a1.set_xscale('log');a1.set_xlim(1e-5,1e-1);a1.set_ylim(0)
a1.set_xlabel('D / B  (answer-direction share of error energy)');a1.set_ylabel(r'Density  (per $\log_{10}$ unit)')
a1.set_title('A   D/B per neuron concentrates at 1/H');a1.legend(frameon=False,fontsize=12.5,loc='upper right')
a1.text(0.98,0.70,f'n = {hist.sum():,.0f}\nneuron-rounds',transform=a1.transAxes,ha='right',va='top',fontsize=12,color='#555')

# B. median D/B per round, by calibration task, in units of 1/H
NAMES=dict(arcc='ARC-C',arce='ARC-E',boolq='BoolQ',hellaswag='HellaSwag',obqa='OBQA',piqa='PIQA',siqa='SIQA',winogrande='Wino.')
rng=np.random.default_rng(0);TK=list(NAMES)
for i,t in enumerate(TK):
    y=H*np.array([r['median_D_over_B'] for r in rows if r['task']==t])
    a2.scatter(i+rng.uniform(-0.22,0.22,len(y)),y,s=11,color=TC['0.3'],alpha=0.55,lw=0,zorder=2)
    a2.plot([i-0.3,i+0.3],[np.median(y)]*2,color=INK,lw=2.2,zorder=3)
a2.axhline(1,color=REF,lw=2.2,ls=(0,(6,3)),zorder=1)
a2.text(len(TK)-0.5,1.03,'1/H',color='#b04a14',ha='right',va='bottom',fontsize=13)
a2.set_xticks(range(len(TK)),[NAMES[t] for t in TK],rotation=35,ha='right');a2.set_xlim(-0.6,len(TK)-0.4)
a2.set_ylim(0,1.5);a2.set_ylabel('Median D / B in a round  (× H)')
a2.set_title('B   ≈ 1/H for every calibration task');a2.grid(axis='x',visible=False)
a2.text(0.02,0.04,'dots: rounds; bar: median',transform=a2.transAxes,fontsize=12,color='#555')

# C. effect of removing D on the actual selection
cnt=np.bincount([r['changed'] for r in rows],minlength=R['max_changed_in_a_round']+1)
a3.bar(np.arange(len(cnt)),cnt,width=0.8,color=TC['0.3'])
a3.set_xticks(range(len(cnt)));a3.set_xlabel(f'Neurons flipped in the round  (of ~{perround:,.0f} quantized per round)');a3.set_ylabel('Rounds')
a3.set_title('C   Removing D barely changes the selection')
a3.text(0.97,0.95,f'{R["changed_total"]:,} / {R["added_total"]:,} flipped\n= {R["changed_total"]/R["added_total"]:.3%}\n{1-R["changed_total"]/R["added_total"]:.2%} unchanged',
        transform=a3.transAxes,ha='right',va='top',fontsize=13,color=INK,bbox=dict(fc='white',ec='#c2c2c2',boxstyle='round,pad=0.4'))
fig.suptitle('Score s = B + H·S + D:  the answer-gradient term D is inert',x=0.012,ha='left',fontsize=19,fontweight='bold')
fig.text(0.012,0.012,f'Qwen3-4B, H = {H}; $B = E\|\Delta y\|^2$, $D = E[(\hat g\cdot\Delta y)^2]$. {nr:,} saved rounds of {R["models"]} compression runs (8 calibration tasks, 20–50% saving), all 36 layers × 9,728 neurons. '
         f'C replays each round\'s selection from its saved BF16 candidates with D removed (the full score reproduces every stored choice); accuracy without D was not re-run. '
         f'Median share of D in the score: {R["D_share_of_score_median"]:.3%}.',fontsize=10.5,color='#555',wrap=True)
fig.tight_layout(rect=(0,0.07,1,0.95))
png=ROOT/'docs/reports/figures/direct_term_ablation.png';fig.savefig(png,dpi=150,facecolor='white');print(png)
