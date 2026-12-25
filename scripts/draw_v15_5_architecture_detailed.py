"""Architecture diagram of STRIP v15.5 (iterative re-scored 1-bit neuron quantization). Output: docs/reports/figures/v15_5_architecture_detailed.png
Set in Computer Modern (the LaTeX default) using the fonts bundled with matplotlib; symbols and code names go through mathtext."""
from pathlib import Path
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Rectangle
from matplotlib.font_manager import FontProperties

ROOT=Path(__file__).resolve().parent.parent
_TTF=Path(matplotlib.get_data_path())/'fonts/ttf'
REG=FontProperties(fname=_TTF/'cmr10.ttf',math_fontfamily='cm');BOLD=FontProperties(fname=_TTF/'cmb10.ttf',math_fontfamily='cm')
plt.rcParams.update({'mathtext.fontset':'cm','axes.unicode_minus':False})
INK='#1f2933';MUTED='#3e4c59';LINE='#7b8794'
BLUE=('#e8f0fb','#2a6fdb');ORANGE=('#fdf1e6','#d9822b');GREEN=('#e9f5ee','#3a9e5f');GREY=('#f3f4f6','#7b8794');PURPLE=('#f1edfa','#7a5cc7')
TITLE=18;BODY=15.5;LABEL=14
TT=lambda s:r'$\mathtt{'+s.replace('_',r'\_')+'}$'   # like \texttt{...}

fig=plt.figure(figsize=(20,13.75),dpi=130);ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,160);ax.set_ylim(0,110);ax.axis('off')

def text(x,y,s,size=BODY,bold=False,color=INK,**kw):
    ax.text(x,y,s,fontproperties=BOLD if bold else REG,fontsize=size,color=color,**kw)

def box(x,y,w,h,title,lines=(),c=GREY):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1.6',fc=c[0],ec=c[1],lw=2))
    text(x+2,y+h-2.4,title,TITLE,True,ha='left',va='top')
    for i,line in enumerate(lines):text(x+2,y+h-7.6-i*3.4,line,BODY,color=MUTED,ha='left',va='top')

def arrow(p,q,color=LINE,lw=2):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=22,lw=lw,color=color,shrinkA=0,shrinkB=1))

def label(x,y,s,**kw):text(x,y,r'$\mathit{'+s.replace(' ',r'\ ')+'}$',LABEL,color=MUTED,**kw)

text(2,107.5,'STRIP v15.5: iterative re-scored neuron quantization (IRNQ), Qwen3-4B',25,True,va='top')
text(2,101.8,'Each MLP neuron is either 1-bit or BF16. Every round re-scores the current model and moves more neurons to 1-bit.',16.5,color=MUTED,va='top')

# ---- inputs (left column)
box(2,78,36,15,'Original model',['Qwen3-4B, BF16, 36 layers','MLP width 9728'],BLUE)
box(2,58,36,15,'Calibration set',['one task, 64k tokens','answer options, gold vs. others'],BLUE)
box(2,38,36,15,'Fixed SVD of '+TT('down_proj'),['rank 128 per layer','from the original weights'],BLUE)

# ---- round loop (middle)
ax.add_patch(FancyBboxPatch((45,5),73,91,boxstyle='round,pad=0,rounding_size=2.4',fc='white',ec=ORANGE[1],lw=2.6,ls=(0,(7,4))))
text(48,94,r'Round $t = 1, \ldots, 32$        target saving $\rho_t = \rho \cdot t\,/\,32$',TITLE,True,color=ORANGE[1],va='top')
X,W=49,56
box(X,70,W,19,'1.  Measure the current model',['log-likelihood of each answer option',r'margin weights: gold $+1$, others $-\mathrm{softmax}(p)$',r'backprop $\rightarrow$ gradient $g$ and SVD relevance $r$'],ORANGE)
box(X,38,W,26,'2.  Score each neuron $j$ still in BF16',[r'$s_j = B_j + H \cdot S_j + D_j$','',
     r'$B_j$   output error if $j$ were 1-bit',
     r'$S_j$   error on SVD directions',
     r'$D_j$   error along gradient $g$'],ORANGE)
text(X+W-2,38+26-7.6,'share of score',BODY-1,color=MUTED,ha='right',va='top')
for i,v in enumerate(['20%','80%',r'$\approx$0%']):text(X+W-2,38+26-7.6-(i+2)*3.4,v,BODY,color=MUTED,ha='right',va='top')
box(X,11,W,21,'3.  Quantize the lowest scores',[r'same count $k_t$ in every layer',r'lowest-scoring neurons $\rightarrow$ 1-bit','nested: never undone'],ORANGE)
arrow((X+W/2,70),(X+W/2,64));arrow((X+W/2,38),(X+W/2,32))
# loop-back: right of the step boxes, orthogonal so it crosses nothing
LX=112
ax.plot([X+W,LX,LX],[21,21,80],color=ORANGE[1],lw=2.4,solid_capstyle='round')
arrow((LX,80),(X+W,80),color=ORANGE[1],lw=2.4)
text(LX+2.2,50.5,'next round',LABEL+1.5,True,color=ORANGE[1],rotation=90,ha='center',va='center')

arrow((38,85.5),(X,85.5));label(41.3,86.6,'weights',va='bottom',ha='center')
arrow((38,65.5),(X,74));label(39.4,71.4,'options',va='bottom',ha='left')
arrow((38,45.5),(X,51));label(39.4,49.6,'U',va='bottom',ha='left')

# ---- outputs (right column)
box(122,62,36,31,'Commit each round',['neuron masks','state hash','checkpoint for resume','KL vs. teacher','(logged only)'],GREY)
box(122,11,36,44,'Final model',['packed 1-bit + BF16','checkpoint, reload verified','','zero-shot eval on 8 tasks:',r'ARC-C, ARC-E, BoolQ,','HellaSwag, OBQA, PIQA,','SIQA, WinoGrande'],GREEN)
arrow((118,77.5),(122,77.5))
arrow((140,62),(140,55))
arrow((X+W,15),(122,24));label(106,9.8,'after round 32',va='top')

# ---- neuron unit inset (bottom left)
ax.add_patch(FancyBboxPatch((2,5),36,28,boxstyle='round,pad=0,rounding_size=1.6',fc=PURPLE[0],ec=PURPLE[1],lw=2))
text(4,30.6,'Unit: one MLP neuron $j$',TITLE,True,va='top')
for i,line in enumerate(['gate row + up row + down column',r'1-bit: sign $\times$ mean $|w|$, groups of 64','BF16: unchanged']):
    text(4,25.6-i*3.1,line,BODY-1.5,color=MUTED,va='top')
y0=7
for lab,x in [('gate',5),('up',15)]:
    for r in range(4):ax.add_patch(Rectangle((x,y0+r*1.5),8,1.2,fc=PURPLE[1] if r==2 else '#d3d8de',ec='none'))
    text(x+4,y0+6.4,lab,LABEL,color=MUTED,ha='center')
for c in range(5):ax.add_patch(Rectangle((26+c*1.6,y0),1.3,5.7,fc=PURPLE[1] if c==2 else '#d3d8de',ec='none'))
text(30,y0+6.4,'down',LABEL,color=MUTED,ha='center')

out=ROOT/'docs/reports/figures/v15_5_architecture_detailed.png';out.parent.mkdir(parents=True,exist_ok=True)
fig.savefig(out,dpi=130,facecolor='white');print(out)
