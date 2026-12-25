"""Visual architecture diagram of STRIP v15.5 (iterative re-scored 1-bit neuron quantization), Reddit Sans font.
Output: docs/reports/figures/v15_5_architecture.png. The neuron grids are schematic (random), not measured data.
A text-heavy version with the score terms: draw_v15_5_architecture_detailed.py."""
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Rectangle
from matplotlib.font_manager import FontProperties

ROOT=Path(__file__).resolve().parent.parent
_TTF=Path(matplotlib.get_data_path())/'fonts/ttf'
_RS=Path.home()/'.local/share/fonts/redditsans'   # Reddit Sans (OFL), static instances made from the Google Fonts variable font
REG=FontProperties(fname=_RS/'RedditSans-Regular.ttf');BOLD=FontProperties(fname=_RS/'RedditSans-Bold.ttf')
INK='#1f2933';MUTED='#52606d';LINE='#7b8794'
BF16='#d5dfec';ONEBIT='#4c2f9e';NEW='#a993e0';GOLD='#3a9e5f';ORANGE='#d9822b';BLUE='#2a6fdb'
rng=np.random.default_rng(3)

fig=plt.figure(figsize=(20,12.4),dpi=130);ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,160);ax.set_ylim(0,99);ax.axis('off')

SCALE=1.3   # all text sizes below are multiplied by this
def text(x,y,s,size=15,bold=False,color=INK,**kw):ax.text(x,y,s,fontproperties=BOLD if bold else REG,fontsize=size*SCALE,color=color,**kw)
def rbox(x,y,w,h,fc='white',ec=LINE,lw=1.8,r=1.4,**kw):ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',fc=fc,ec=ec,lw=lw,**kw))
def arrow(p,q,color=LINE,lw=2.2,ms=22):ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=ms,lw=lw,color=color,shrinkA=0,shrinkB=0))
def cell(x,y,w,h,c):ax.add_patch(Rectangle((x,y),w,h,fc=c,ec='white',lw=1.2))

def grid(x,y,rows,cols,old,new=0,cw=1.1,ch=1.9,seed=0):
    """Neuron grid, one row per layer. old / new = 1-bit neurons per row before / added this round (same count in every row, nested)."""
    g=np.random.default_rng(seed)
    for r in range(rows):
        rank=np.argsort(g.permutation(cols))
        for c in range(cols):cell(x+c*cw,y+r*ch,cw,ch,ONEBIT if rank[c]<old else (NEW if rank[c]<old+new else BF16))

text(2,96.5,'STRIP v15.5: iterative re-scored neuron quantization',26,True,va='top')

# ---------------- inputs
rbox(2,66,26,22,fc='#f4f7fb',ec=BLUE,lw=2)
text(15,85.6,'Original model',16,True,ha='center',va='top')
for i in range(6):rbox(6,68.5+i*2.4,18,1.7,fc=BLUE if i%2 else '#6b9ae8',ec='none',r=.5)
rbox(2,40,26,22,fc='#f4fbf6',ec=GOLD,lw=2)
text(15,59.6,'Calibration task',16,True,ha='center',va='top')
rbox(5,49.6,20,4.2,fc='white',ec=LINE,lw=1.2,r=.8);text(15,51.7,'question',13,color=MUTED,ha='center',va='center')
for i,ok in enumerate([False,True,False,False]):
    rbox(5+i*5.2,42.6,4.4,4.6,fc=GOLD if ok else 'white',ec=GOLD if ok else LINE,lw=1.2,r=.8)
    text(7.2+i*5.2,44.9,'ABCD'[i],13,ok,color='white' if ok else MUTED,ha='center',va='center')

# ---------------- one round
rbox(34,34,90,56,fc='white',ec=ORANGE,lw=2.6,r=2.4,ls=(0,(7,4)))
text(79,85.6,'one round',18,True,color=ORANGE,ha='center',va='top')
PY,PH,PW=44,36,26;xs=[38,68,96]
for x,t in zip(xs,['1  Measure','2  Score neurons','3  Quantize lowest']):
    rbox(x,PY,PW,PH,fc='#fdf6ee',ec=ORANGE,lw=2)
    text(x+PW/2,PY+PH-1.8,t,16,True,ha='center',va='top')
# 1: forward and backward pass through the current (partly 1-bit) model
for i in range(7):rbox(xs[0]+8,PY+6+i*3.0,10,2.0,fc=NEW if i in (1,4) else BF16,ec='none',r=.5)
arrow((xs[0]+3.8,PY+6.5),(xs[0]+3.8,PY+26.5),lw=2.6,ms=24)
arrow((xs[0]+22.2,PY+26.5),(xs[0]+22.2,PY+6.5),color=ORANGE,lw=2.6,ms=24)
text(xs[0]+1.4,PY+3.2,'forward',13,color=MUTED,ha='left',va='center')
text(xs[0]+PW-1.4,PY+3.2,'backward',13,color=ORANGE,ha='right',va='center')
# 2: one score per BF16 neuron; the lowest are marked
h=rng.uniform(.18,1,14);low=np.argsort(h)[:4]
for i,v in enumerate(h):ax.add_patch(Rectangle((xs[1]+2.6+i*1.5,PY+6),1.15,v*21,fc=NEW if i in low else '#8aa4c8',ec='none'))
ax.plot([xs[1]+2,xs[1]+PW-2],[PY+6,PY+6],color=INK,lw=1.2)
text(xs[1]+PW/2,PY+3.2,'lowest = least harmful',13,color=MUTED,ha='center',va='center')
# 3: the same number of new 1-bit neurons in every layer
grid(xs[2]+2.6,PY+6,8,19,old=4,new=3,cw=1.09,ch=2.6,seed=5)
text(xs[2]+PW/2,PY+3.2,'same count per layer',13,color=MUTED,ha='center',va='center')
arrow((xs[0]+PW,PY+PH/2),(xs[1],PY+PH/2));arrow((xs[1]+PW,PY+PH/2),(xs[2],PY+PH/2))
# loop back to step 1
ax.plot([xs[2]+PW/2]*2,[PY,38.5],color=ORANGE,lw=2.6);ax.plot([xs[2]+PW/2,xs[0]+PW/2],[38.5,38.5],color=ORANGE,lw=2.6)
arrow((xs[0]+PW/2,38.5),(xs[0]+PW/2,PY),color=ORANGE,lw=2.6,ms=24)
rbox(xs[1]+PW/2-12.5,36.3,25,4.4,fc='white',ec='none',zorder=3)
text(xs[1]+PW/2,38.5,'repeat for 32 rounds',16,True,color=ORANGE,ha='center',va='center',zorder=4)
arrow((28,77),(34,77));arrow((28,51),(34,58))

# ---------------- output
rbox(130,40,28,48,fc='#f4fbf6',ec=GOLD,lw=2)
text(144,85.6,'Mixed-precision model',16,True,ha='center',va='top')
grid(132.6,59,8,21,old=9,cw=1.09,ch=2.35,seed=11)
text(144,55.6,'evaluated on 8 tasks',13,color=MUTED,ha='center',va='center')
for i,t in enumerate(['ARC-C','ARC-E','BoolQ','HSwag','OBQA','PIQA','SIQA','Wino']):
    cx=131.9+(i%4)*6.15;cy=47.8 if i<4 else 42.6
    rbox(cx,cy,5.85,3.9,fc='white',ec=GOLD,lw=1.2,r=.7);text(cx+2.925,cy+1.95,t,9.3,ha='center',va='center')
arrow((124,62),(130,62))

# ---------------- growth over the rounds (bottom strip)
text(2,30.8,'The 1-bit set grows every round and is never undone',18,True,va='top')
for i,(lab,old,new) in enumerate([('round 1',0,1),('round 8',5,1),('round 16',9,2),('round 32',16,2)]):
    x=2+i*32
    grid(x,3,8,24,old=old,new=new,cw=1.12,ch=2.3,seed=21)
    text(x+13.4,24.2,lab,15,True,ha='center',va='center')
    if i<3:arrow((x+27.6,12.2),(x+31.2,12.2),lw=2,ms=18)
lx=133
for j,(c,t) in enumerate([(BF16,'BF16 neuron'),(NEW,'turned 1-bit this round'),(ONEBIT,'1-bit neuron')]):
    cell(lx,21.6-j*4.6,2.2,2.8,c);text(lx+3.4,23.0-j*4.6,t,14,va='center')
text(lx,8.2,'each row = one layer',13.5,color=MUTED,va='center')
text(lx,5.0,'each cell = one MLP neuron',13.5,color=MUTED,va='center')

out=ROOT/'docs/reports/figures/v15_5_architecture.png';out.parent.mkdir(parents=True,exist_ok=True)
fig.savefig(out,dpi=130,facecolor='white');print(out)
