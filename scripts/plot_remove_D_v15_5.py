"""One simple figure supporting removal of the gradient-direction error D from the v15.5 score.
Reads logs/summaries/stripv15_5_1bit/direct_term_ablation.json (made by direct_term_ablation_v15_5.py).
Output: docs/reports/figures/remove_gradient_direction_error.png
"""
import json
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parent.parent
R=json.loads((ROOT/'logs/summaries/stripv15_5_1bit/direct_term_ablation.json').read_text())
RS=Path.home()/'.local/share/fonts/redditsans'
for t in RS.glob('RedditSans-*.ttf'):font_manager.fontManager.addfont(str(t))
if list(RS.glob('RedditSans-*.ttf')):plt.rcParams['font.family']='Reddit Sans'
plt.rcParams.update({'font.size':15,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#888','xtick.color':'#444','ytick.color':'#444'})
INK='#222';BLUE='#338ced';ORANGE='#f47230'

hist=np.array(R['hist_log10_D_over_B']);bins=np.array(R['hist_bins'])
c=(bins[:-1]+bins[1:])/2;dens=hist/hist.sum()/(bins[1]-bins[0])
keep=(c>-7)&(c<-1)
fig,ax=plt.subplots(figsize=(10,5.6))
ax.fill_between(c[keep],dens[keep],color=BLUE,alpha=0.85,lw=0,step='mid')
lh=np.log10(R['one_over_H'])
ax.axvline(lh,color=ORANGE,lw=2.2,ls='--')
ax.text(lh+0.08,dens.max()*0.97,'1/H = 1/2560',color=ORANGE,fontsize=15,va='top')
ax.set_xticks(range(-7,0));ax.set_xticklabels([f'$10^{{{k}}}$' for k in range(-7,0)])
ax.set_yticks([]);ax.spines['left'].set_visible(False)
ax.set_xlabel('D / B per neuron   (gradient-direction error ÷ total output error)',color=INK)
unchanged=1-R['changed_total']/R['added_total']
ax.text(0.02,0.95,f'Without D, {unchanged:.2%} of\n1-bit selections are unchanged',transform=ax.transAxes,
        fontsize=17,fontweight='bold',color=INK,va='top')
ax.text(0.02,0.74,f'{R["changed_total"]:,} of {R["added_total"]:,} neurons\n{R["rounds"]:,} rounds, {R["models"]} runs\n'
        f'D = {R["D_share_of_score_median"]:.3%} of the score (median)',transform=ax.transAxes,fontsize=13.5,color='#555',va='top',linespacing=1.4)
fig.suptitle('The gradient-direction error D holds only ~1/H of the error energy',x=0.012,ha='left',fontsize=19,fontweight='bold',color=INK)
fig.tight_layout(rect=(0,0,1,0.95))
out=ROOT/'docs/reports/figures/remove_gradient_direction_error.png'
fig.savefig(out,dpi=200);print(out)
