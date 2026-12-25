"""LaTeX tables of STRIP v15.5 accuracy (all GPU runs merged) with the BF16 and GISP baselines, plus PNG renderings in the LaTeX font.
Outputs (docs/reports/):
  v15_5_results_table.tex        + figures/v15_5_results_table.png        one table, all targets
  v15_5_results_table_split.tex  + figures/v15_5_results_table_{1,2}.png  two tables: targets 0.2/0.3 and 0.4/0.5
Baselines come from docs/reports/baselines/qwen3_4b_baselines.json (same model, splits and evaluation protocol).
"""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
B=ROOT/'logs/summaries/stripv15_5_1bit/Qwen3-4B';A=ROOT/'npz_artifacts/stripv15_5_1bit/Qwen3-4B'
MAIN='v15_5_1bit_r32_qwen3_4b_gpu0_20261221_1803'
TASKS=['arcc','arce','boolq','hellaswag','obqa','piqa','siqa','winogrande']
NAMES=dict(arcc='ARC-C',arce='ARC-E',boolq='BoolQ',hellaswag='HellaSwag',obqa='OBQA',piqa='PIQA',siqa='SIQA',winogrande='Wino.')
NORM=['arcc','arce','hellaswag','obqa','piqa']   # tasks that also report length-normalised accuracy
COLS=[(t,m) for t in TASKS for m in (('acc','acc_norm') if t in NORM else ('acc',))]
ALL=(0.2,0.3,0.4,0.5);SPLIT=[(0.2,0.3),(0.4,0.5)]
BASE=json.loads((ROOT/'docs/reports/baselines/qwen3_4b_baselines.json').read_text())

runs=[MAIN]+json.loads((B/MAIN/'audit_combine.json').read_text())['runs']
rows={};kl={};saved={}
for run in runs:
    if not (B/run/'status.json').exists():continue
    for key,row in json.loads((B/run/'status.json').read_text())['models'].items():
        ds=row.get('datasets',{})
        if row.get('status')=='complete' and all(t in ds for t in TASKS) and key not in rows:
            rows[key]={(t,m):ds[t].get(m) for t,m in COLS};saved[key]=row.get('serialized_savings',row.get('actual_savings'))
            task,r=key.split('/')
            f=A/run/'audit'/f'{task}_save_{float(r):g}.json'
            if f.exists():kl[key]=json.loads(f.read_text())['rounds'][-1]['kl']

def both(src):
    """{'acc':{task:v},'acc_norm':{task:v}} -> {(task,metric):v}"""
    return {(t,m):src.get(m,{}).get(t) for t,m in COLS}
def line(kind,label,target,accs,save,k=None,diag=None):
    """One table row. accs: {(task,metric): value or None}; None -> not comparable / not run."""
    return dict(kind=kind,label=label,target=target,accs=accs,saved=save,kl=k,diag=diag)

def body(savings):
    """Sections: (title, rows). Missing v15.5 models are rows with accs=None."""
    d=BASE['dense_bf16'];out=[('',[line('base','BF16 (original)','--',both(d),0.0)])]
    v=[]
    for task in TASKS:
        for r in savings:
            key=f'{task}/{r}'
            v.append(line('v155',NAMES[task] if r==savings[0] else '',f'{r:.1f}',rows.get(key),saved.get(key),kl.get(key),task))
    out.append(('STRIP v15.5 (calibrated on one task)',v))
    for m in ('gisp_pruning','gisp_2bit'):
        g=BASE['methods'][m];out.append(('',
            [line('base',g['label'] if i==0 else '',f'{r:.1f}',both(g['targets'][f'{r:g}']),g['targets'][f'{r:g}']['byte_saving']) for i,r in enumerate(savings)]))
    return out

def cells(x):
    if x['accs'] is None:return ['--']*(len(COLS)+4)
    a=x['accs'];acc=[a.get((t,'acc')) for t in TASKS]
    nrm=[a.get((t,'acc_norm')) if t in NORM else a.get((t,'acc')) for t in TASKS]   # acc_norm where the task has it, else acc
    mean=lambda v:sum(v)/len(v) if None not in v else None
    f=lambda v,n=3:'--' if v is None else f'{v:.{n}f}'
    return [f(x['saved'],2)]+[f(a.get(c)) for c in COLS]+[f(mean(acc)),f(mean(nrm)),f(x['kl'],2)]
def isdiag(x,j):   # j indexes cells(); both columns of the calibration task are bold
    return x['diag'] is not None and 1<=j<=len(COLS) and COLS[j-1][0]==x['diag']

def finished(savings):return sum(f'{t}/{r}' in rows for t in TASKS for r in savings)
NOTE=('Bold: the calibration task itself. acc / norm: plain and length-normalised accuracy, both reported where the task has both. Mean acc: 8-task mean of acc; Mean norm: the same with norm in place of acc where the task has it. KL: final teacher-choice KL on the calibration task. '
      'Saved: whole-model stored bytes saved. GISP calibrates once on a 7-task mix; GISP pruning only zeroes weights (bytes unchanged); GISP 2-bit stores the selected '
      'decoder weights in INT2; its target is the selected decoder fraction. BF16: the unmodified model under the same protocol. '
      '-- = not available or still running.')

def latex(savings,caption,label):
    n=len(COLS)+6
    h1=['Calibration','Target','Saved']+[(r'\multicolumn{2}{c}{%s}'%NAMES[t] if t in NORM else NAMES[t]) for t in TASKS]+[r'\multicolumn{2}{c}{Mean}','KL']
    h2=['','','']+[('acc & norm' if t in NORM else '') for t in TASKS]+['acc & norm','']
    rules=[];c=4
    for t in TASKS+['mean']:
        if t in NORM or t=='mean':rules.append(r'\cmidrule(lr){%d-%d}'%(c,c+1));c+=2
        else:c+=1
    L=[r'\begin{table*}[t]',r'\centering',r'\small',r'\setlength{\tabcolsep}{3pt}',
       r'\begin{tabular}{ll'+'r'*(n-2)+'}',r'\toprule',' & '.join(h1)+r' \\',''.join(rules),' & '.join(h2)+r' \\']
    for title,rs in body(savings):
        L.append(r'\midrule')
        if title:L.append(r'\multicolumn{%d}{l}{\textit{'%n+title+r'}} \\')
        for x in rs:
            c=[(r'\textbf{%s}'%v if isdiag(x,i) and v!='--' else v) for i,v in enumerate(cells(x))]
            L.append(f"{x['label']} & {x['target']} & "+' & '.join(c)+r' \\')
    return L+[r'\bottomrule',r'\end{tabular}',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\end{table*}']

base='Qwen3-4B, zero-shot accuracy (\\texttt{acc}, and \\texttt{acc\\_norm} where available) on eight tasks with one evaluation protocol. '
(ROOT/'docs/reports/v15_5_results_table.tex').write_text('\n'.join(latex(ALL,base+NOTE+f' ({len(rows)} of 32 STRIP v15.5 models finished.)','tab:v155_results'))+'\n')
caps=['targets 0.2 and 0.3','targets 0.4 and 0.5']
split=[]
for i,(sv,cap) in enumerate(zip(SPLIT,caps)):
    if i:split.append('')
    split+=latex(sv,base.replace('eight tasks',f'eight tasks, {cap}')+NOTE+f' ({finished(sv)} of 16 STRIP v15.5 models finished.)',f'tab:v155_results_{i+1}')
(ROOT/'docs/reports/v15_5_results_table_split.tex').write_text('\n'.join(split)+'\n')
print('tables:',len(rows),'v15.5 models + BF16 + GISP pruning + GISP 2-bit')

# ---- PNG renderings (no LaTeX on this server: matplotlib in booktabs style, Computer Modern font)
import textwrap
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
_TTF=Path(matplotlib.get_data_path())/'fonts/ttf'
REG=FontProperties(fname=_TTF/'cmr10.ttf');BOLD=FontProperties(fname=_TTF/'cmb10.ttf')   # Computer Modern, the LaTeX default font
DASH='|'   # cmr10 stores the en dash (LaTeX "--") at the code point of '|'
FS=13
NUM=len(COLS)+4;X0,X1=0.255,0.992
XS=[0.006,0.118]+[X0+(X1-X0)*i/(NUM-1) for i in range(NUM)]   # left edges for the 2 text columns, right edges for numbers

def png(savings,path,title=None):
    secs=body(savings);LH=0.78;GAP=0.22;T=1.3 if title else 0
    nrows=sum(len(r) for _,r in secs);ntitles=sum(1 for t,_ in secs if t)
    note=textwrap.wrap(NOTE.replace('--',DASH),230)
    H=T+2.0+nrows*LH+ntitles*LH+GAP*2*len(secs)+0.3+len(note)*0.72
    fig=plt.figure(figsize=(18.5,H*0.36));ax=fig.add_axes([0.01,0.01,0.98,0.98]);ax.set_xlim(0,1);ax.set_ylim(H,0);ax.axis('off')
    rule=lambda y,lw:ax.plot([0,0.995],[y,y],color='black',lw=lw)
    if title:ax.text(0.003,0.05,title,fontproperties=BOLD,fontsize=FS+1.5,va='top')
    rule(T+0.2,1.4)
    ax.text(XS[0],T+1.15,'Calibration',ha='left',va='center',fontsize=FS,fontproperties=BOLD)
    ax.text(XS[1],T+1.15,'Target',ha='left',va='center',fontsize=FS,fontproperties=BOLD)
    ax.text(XS[2],T+1.15,'Saved',ha='right',va='center',fontsize=FS,fontproperties=BOLD)
    groups=[(NAMES[t],[j for j,c in enumerate(COLS) if c[0]==t]) for t in TASKS]+[('Mean',[len(COLS),len(COLS)+1])]
    xs=XS[3:]
    for name,js in groups:
        if len(js)==2:
            l,r=xs[js[0]]-0.045,xs[js[1]]
            ax.text((l+r)/2+0.004,T+0.75,name,ha='center',va='center',fontsize=FS,fontproperties=BOLD)
            ax.plot([l+0.006,r],[T+1.12,T+1.12],color='black',lw=0.6)
            for j,sub in zip(js,('acc','norm')):ax.text(xs[j],T+1.5,sub,ha='right',va='center',fontsize=FS-1.5,fontproperties=REG)
        else:ax.text(xs[js[0]],T+1.15,name,ha='right',va='center',fontsize=FS,fontproperties=BOLD)
    ax.text(xs[-1],T+1.15,'KL',ha='right',va='center',fontsize=FS,fontproperties=BOLD)
    y=T+1.9
    for s,(sec,rs) in enumerate(secs):
        rule(y,0.7);y+=GAP+LH*0.5
        if sec:ax.text(XS[0],y,sec,fontproperties=REG,fontsize=FS-1.5,va='center',color='#555555');y+=LH
        for x in rs:
            ax.text(XS[0],y,x['label'],ha='left',va='center',fontproperties=REG,fontsize=FS)
            ax.text(XS[1],y,x['target'].replace('--',DASH),ha='left',va='center',fontproperties=REG,fontsize=FS)
            for j,(xx,v) in enumerate(zip(XS[2:],cells(x))):
                bold=isdiag(x,j) and v!='--'
                ax.text(xx,y,v.replace('--',DASH),ha='right',va='center',fontproperties=BOLD if bold else REG,fontsize=FS)
            y+=LH
        y+=GAP-LH*0.5
    rule(y,1.4)
    ax.text(0.003,y+0.45,'\n'.join(note),fontproperties=REG,fontsize=11,va='top',linespacing=1.4)
    fig.savefig(path,dpi=160,facecolor='white');plt.close(fig);print(path)

FIG=ROOT/'docs/reports/figures'
png(ALL,FIG/'v15_5_results_table.png')
for i,sv in enumerate(SPLIT):png(sv,FIG/f'v15_5_results_table_{i+1}.png',f'Table {i+1}. Targets {sv[0]} and {sv[1]}')
