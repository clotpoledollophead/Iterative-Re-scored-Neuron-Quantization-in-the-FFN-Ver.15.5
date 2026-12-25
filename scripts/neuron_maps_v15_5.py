"""Record which MLP neurons a STRIPv15.5 run compressed, per model and across calibration tasks.

Reads only finished outputs (compression.json + per-round current_importance.pt); method code is untouched.
Per model  -> <output dir>/neuron_map.{json,npz,png}
Cross-task -> logs/summaries/<family>/Qwen3-4B/<run>/neuron_maps/{agreement,jaccard}_save_X.png, overlap.json
Safe to run repeatedly while the experiment is in progress (existing per-model maps are kept).
"""
import argparse,json
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent.parent
TASKS=['arcc','arce','boolq','hellaswag','obqa','piqa','siqa','winogrande']

def mask_of(memberships,layers,width):
    mask=np.zeros((layers,width),dtype=bool)
    for row in memberships:
        if row['indices']:mask[row['layer'],np.asarray(row['indices'],dtype=np.int64)]=True
    return mask

def plot_model(mask,scores,title,path,bits):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    layers,width=mask.shape
    fig,axes=plt.subplots(1,3,figsize=(18,7),gridspec_kw=dict(width_ratios=[6,6,1]))
    axes[0].imshow(mask,aspect='auto',interpolation='nearest',cmap='Greys',vmin=0,vmax=1)
    axes[0].set_title(f'{bits}-bit neurons (black) / BF16 neurons (white), original neuron index');axes[0].set_xlabel('MLP neuron index');axes[0].set_ylabel('Layer')
    if scores is not None:
        order=np.argsort(scores,axis=1,kind='stable')
        axes[1].imshow(np.take_along_axis(mask,order,1),aspect='auto',interpolation='nearest',cmap='Greys',vmin=0,vmax=1)
        axes[1].set_title('Same, neurons sorted by last-round score per layer');axes[1].set_xlabel('Neuron rank (low score first)')
    axes[1].set_yticks([])
    axes[2].barh(np.arange(layers),mask.mean(1),color='0.3');axes[2].set_ylim(layers-.5,-.5);axes[2].set_xlim(0,1)
    axes[2].set_title(f'{bits}-bit fraction');axes[2].set_yticks([])
    fig.suptitle(title);fig.tight_layout();fig.savefig(path,dpi=110);plt.close(fig)

def cross_task(out,masks_by_saving,bits):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    out.mkdir(parents=True,exist_ok=True);overlap={}
    for ratio,masks in sorted(masks_by_saving.items()):
        if len(masks)<2:continue
        names=[t for t in TASKS if t in masks];count=sum(masks[t].astype(np.int16) for t in names)
        fig,ax=plt.subplots(figsize=(14,7))
        im=ax.imshow(count,aspect='auto',interpolation='nearest',cmap='magma',vmin=0,vmax=len(names))
        ax.set_title(f'Saving {ratio:g}: number of calibration tasks compressing each neuron ({len(names)} tasks)')
        ax.set_xlabel('MLP neuron index');ax.set_ylabel('Layer');fig.colorbar(im,ax=ax)
        fig.tight_layout();fig.savefig(out/f'agreement_save_{ratio:g}.png',dpi=110);plt.close(fig)
        jac=np.zeros((len(names),len(names)))
        for a,x in enumerate(names):
            for b,y in enumerate(names):
                u=np.logical_or(masks[x],masks[y]).sum();jac[a,b]=np.logical_and(masks[x],masks[y]).sum()/u if u else 1.
        plot_jaccard(names,jac,ratio,bits,out/f'jaccard_save_{ratio:g}.png')
        np.savez_compressed(out/f'agreement_save_{ratio:g}.npz',count=count,tasks=np.asarray(names))
        overlap[f'{ratio:g}']=dict(tasks=names,jaccard=jac.round(4).tolist(),
            neurons_compressed_by_all=int((count==len(names)).sum()),neurons_compressed_by_any=int((count>0).sum()),
            neurons_total=int(count.size))
    (out/'overlap.json').write_text(json.dumps(overlap,indent=2)+'\n')
    return overlap

REDDIT_SANS=Path.home()/'.local/share/fonts/redditsans'
def plot_jaccard(names,jac,ratio,bits,path):
    """Cross-task Jaccard heatmap, large Reddit Sans text (falls back to the default font if it is not installed)."""
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    from matplotlib import font_manager
    rc={}
    if (REDDIT_SANS/'RedditSans-Regular.ttf').exists():
        for f in ('RedditSans-Regular.ttf','RedditSans-Bold.ttf'):font_manager.fontManager.addfont(str(REDDIT_SANS/f))
        rc={'font.family':'Reddit Sans'}
    n=len(names)
    with plt.rc_context(rc):
        # fixed geometry in inches, so a tile is the same size in every PNG whatever the task count
        T=1.05;L,B,TOP=1.9,1.75,0.95;W=max(9.0,L+n*T+1.6);H=B+n*T+TOP
        fig=plt.figure(figsize=(W,H))
        ax=fig.add_axes([L/W,B/H,n*T/W,n*T/H]);cax=fig.add_axes([(L+n*T+0.3)/W,B/H,0.28/W,n*T/H])
        im=ax.imshow(jac,vmin=0,vmax=1,cmap='viridis',aspect='equal')
        ax.set_xticks(range(n),names,rotation=45,ha='right',rotation_mode='anchor',fontsize=17);ax.set_yticks(range(n),names,fontsize=17)
        for a in range(n):
            for b in range(n):ax.text(b,a,f'{jac[a,b]:.2f}',ha='center',va='center',color='w' if jac[a,b]<.6 else 'k',fontsize=16)
        ax.set_title(f'Saving {ratio:g}: Jaccard overlap of {bits}-bit neuron sets',fontsize=19,weight='bold',pad=14)
        cb=fig.colorbar(im,cax=cax);cb.ax.tick_params(labelsize=15)
        fig.savefig(path,dpi=130,bbox_inches='tight',pad_inches=0.25);plt.close(fig)   # crop only: tile size unchanged

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--family',default='stripv15_5_1bit');args=p.parse_args()
    outputs=ROOT/'outputs'/args.family/'Qwen3-4B';artifacts=ROOT/'npz_artifacts'/args.family/'Qwen3-4B'/args.run
    masks={}
    for path in sorted(outputs.glob(f'*/save_*/{args.run}_*/compression.json')):
        dest=path.parent;task=dest.parent.parent.name;ratio=float(dest.parent.name[5:])
        if not (dest/'neuron_map.npz').exists():
            result=json.loads(path.read_text());bits=result['settings']['bits']
            layers=len(result['layers']);width=result['layers'][0]['lowbit_count']+result['layers'][0]['bf16_count']
            mask=mask_of(result['memberships'],layers,width)
            rounds=sorted((artifacts/task/f'save_{ratio:g}').glob('round_*/current_importance.pt'))
            scores=np.stack([s['score'].float().numpy() for s in torch.load(rounds[-1],weights_only=False)['scores']]) if rounds else None
            arrays=dict(lowbit_mask=mask)
            if scores is not None:arrays['last_round_score']=scores.astype(np.float32)
            np.savez_compressed(dest/'neuron_map.npz',**arrays)
            (dest/'neuron_map.json').write_text(json.dumps(dict(task=task,saving=ratio,bits=bits,layers=layers,neurons_per_layer=width,
                compressed_neurons_total=int(mask.sum()),compressed_fraction_total=float(mask.mean()),
                compressed_neurons_per_layer=mask.sum(1).astype(int).tolist(),importance_rounds=len(rounds),
                compressed_indices=[np.flatnonzero(r).tolist() for r in mask]))+'\n')
            plot_model(mask,scores,f'{args.run}: {task}, saving {ratio:g} ({bits}-bit), {int(mask.sum()):,} / {mask.size:,} neurons compressed ({mask.mean():.1%})',dest/'neuron_map.png',bits)
            print('map',task,ratio,int(mask.sum()),flush=True)
        masks.setdefault(ratio,{})[task]=np.load(dest/'neuron_map.npz')['lowbit_mask']
    bits=1 if args.family.endswith('1bit') else 2
    overlap=cross_task(ROOT/'logs/summaries'/args.family/'Qwen3-4B'/args.run/'neuron_maps',masks,bits)
    print('cross-task savings:',list(overlap))

if __name__=='__main__':main()
