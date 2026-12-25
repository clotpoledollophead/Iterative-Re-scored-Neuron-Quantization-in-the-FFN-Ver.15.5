"""Readable V14 score/resource curves and structural budget diagnostics."""
import csv,json
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure


def plot(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    runs=[]
    for path in sorted(root.glob('save_*/metrics.json')):
        data=json.loads(path.read_text());runs.append(data)
    if not runs:
        history_file=root/'historical_baselines.json'
        if history_file.exists():
            from .history import plot_comparisons
            plot_comparisons(root,[],json.loads(history_file.read_text()))
        return
    runs.sort(key=lambda r:r['budget']['actual_savings'])
    rows=[]
    for r in runs:
        b=r['budget']
        for task,score in r.get('datasets',{}).items():
            rows.append(dict(model=r['model'],method=r['method'],target_savings=b['requested_savings'],actual_savings=b['actual_savings'],
                dataset=task,accuracy=score['accuracy'],acc=score.get('acc',''),acc_norm=score.get('acc_norm',''),
                primary_metric=score.get('primary_metric',''),samples=score.get('samples',''),latency_ms_per_example=score['evaluation_ms_per_example'],
                model_memory_GiB=b['after']['total_bytes']/2**30,peak_memory_GiB=score['peak_cuda_allocated_bytes']/2**30
                if score.get('peak_cuda_allocated_bytes') is not None else '',quality_accepted=r['quality_accepted']))
    if rows:
        with (root/'comparison.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        tasks=sorted({r['dataset'] for r in rows})
        for field,filename,label in [('accuracy','accuracy_vs_total_savings','Accuracy (%)'),
                ('latency_ms_per_example','latency_vs_total_savings','Likelihood latency (ms/example)'),
                ('peak_memory_GiB','peak_memory_vs_total_savings','Peak CUDA allocated (GiB)')]:
            if runs[0].get('scores_only') and field!='accuracy':continue
            fig=Figure(figsize=(10,6));ax=fig.subplots()
            for task in tasks:
                values=[r for r in rows if r['dataset']==task and r[field] not in ('',None)]
                if values:ax.plot([100*r['actual_savings'] for r in values],
                    [(100 if field=='accuracy' else 1)*r[field] for r in values],'o-',label=task.upper())
            ax.set(xlabel='Actual whole-model weight savings (%)',ylabel=label,title='STRIPv14 | '+runs[0]['model'])
            ax.grid(alpha=.25)
            if ax.lines:ax.legend()
            fig.tight_layout();fig.savefig(root/(filename+'.png'),dpi=160)
    if rows:
        fig=Figure(figsize=(16,8));axes=fig.subplots(2,4,squeeze=False).ravel()
        for ax,task in zip(axes,tasks):
            for field,style in [('acc','o-'),('acc_norm','s--')]:
                vals=[r for r in rows if r['dataset']==task and r.get(field,'')!='']
                if vals:ax.plot([100*r['actual_savings'] for r in vals],[100*r[field] for r in vals],style,label=field)
            ax.set(title=task.upper(),xlabel='Whole-model savings (%)',ylabel='Accuracy (%)',ylim=(0,100));ax.grid(alpha=.25)
            if ax.lines:ax.legend(fontsize=8)
        for ax in axes[len(tasks):]:ax.set_visible(False)
        fig.suptitle('Native GISP metrics | acc and acc_norm retained separately');fig.tight_layout();fig.savefig(root/'accuracy_metrics_by_dataset.png',dpi=160)
    fig=Figure(figsize=(10,6));ax=fig.subplots()
    ax.plot([100*r['budget']['actual_savings'] for r in runs],[r['budget']['after']['total_bytes']/2**30 for r in runs],'o-')
    ax.set(xlabel='Actual whole-model weight savings (%)',ylabel='Deployed tensor storage (GiB)',title='STRIPv14 | Model weight memory')
    ax.grid(alpha=.25);fig.tight_layout();fig.savefig(root/'model_memory_vs_total_savings.png',dpi=160)
    profiles=[]
    for result in runs:
        for row in result.get('forward_profile',{}).get('measurements',[]):
            profiles.append(dict(actual_savings=result['budget']['actual_savings'],**{k:v for k,v in row.items() if k!='repeat_ms'}))
    if profiles:
        with (root/'forward_latency.csv').open('w') as f:
            fields=list(dict.fromkeys(k for row in profiles for k in row));w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(profiles)
        fig=Figure(figsize=(10,6));ax=fig.subplots()
        keys=sorted({(r['kind'],r['batch'],r.get('sequence_length',r.get('context_length'))) for r in profiles})
        for kind,batch,length in keys:
            selected=[r for r in profiles if (r['kind'],r['batch'],r.get('sequence_length',r.get('context_length')))==(kind,batch,length)]
            ax.plot([100*r['actual_savings'] for r in selected],[r['median_forward_ms'] for r in selected],'o-',label=f'{kind}: B={batch}, T={length}')
        ax.set(xlabel='Actual whole-model weight savings (%)',ylabel='Median forward latency (ms)',title='STRIPv14 | Warm forward timings')
        ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(root/'forward_latency_vs_total_savings.png',dpi=160)
    for result in runs:
        b=result['budget'];layers=b['layers'];dest=root/('save_'+str(b['requested_savings']).replace('.','p'));dest.mkdir(exist_ok=True)
        if not layers:continue
        from .layer_plots import plot_layer_dimensions
        plot_layer_dimensions(b,dest)
        fig=Figure(figsize=(13,7));axes=fig.subplots(2,1)
        x=[l['layer'] for l in layers]
        axes[0].plot(x,[l['score_dim'] for l in layers],'o-',label='Q/K width')
        axes[0].plot(x,[l['value_dim'] for l in layers],'s-',label='V width')
        axes[0].set(ylabel='Per-head dimensions');axes[0].legend();axes[0].grid(alpha=.2)
        axes[1].plot(x,[l['mlp_width'] for l in layers],'o-',label='Total retained')
        if all('mlp_int4_channels' in l for l in layers):
            axes[1].plot(x,[l['mlp_int4_channels'] for l in layers],'s-',label='INT4 channels')
            axes[1].plot(x,[l['mlp_width']-l['mlp_int4_channels'] for l in layers],'^-',label='BF16 channels')
        axes[1].set(xlabel='Layer',ylabel='MLP channels');axes[1].grid(alpha=.25);axes[1].legend()
        fig.tight_layout();fig.savefig(dest/'attention_dimensions_and_mlp_widths.png',dpi=160)
        if b.get('algorithm','').startswith('hybrid_'):
            allocation=[dict(layer=l['layer'],qk_dim=l['score_dim'],vo_dim=l['value_dim'],
                mlp_int4_fraction=l['mlp_int4_fraction'],attention_saved_bytes=l['attention_saved_bytes'],
                mlp_saved_bytes=l['mlp_saved_bytes'],block_error=l['block_probe_relative_squared_error']) for l in layers]
            with (dest/'hybrid_budget_allocation.csv').open('w') as f:
                writer=csv.DictWriter(f,fieldnames=list(allocation[0]));writer.writeheader();writer.writerows(allocation)
            fig=Figure(figsize=(12,6));ax=fig.subplots()
            av=np.array([r['attention_saved_bytes'] for r in allocation])/2**20
            mv=np.array([r['mlp_saved_bytes'] for r in allocation])/2**20
            ax.bar(x,av,label='Attention structural pruning');ax.bar(x,mv,bottom=av,label='MLP INT4')
            ax.set(xlabel='Layer',ylabel='Weight storage saved (MiB)',title='Hybrid | Adaptive compression budget')
            ax.legend();fig.tight_layout();fig.savefig(dest/'hybrid_budget_allocation.png',dpi=160)
        if all('teacher_response_kl' in l for l in layers):
            action_rows=[dict(layer=l['layer'],attention_output_error=l['attention_output_error'],
                attention_map_kl=l['attention_map_kl'],mlp_quantization_error=l['mlp_quantization_error'],
                teacher_response_kl=l['teacher_response_kl'],teacher_response_kl_increase=l['teacher_response_kl_increase'],selection_score=l.get('selection_score',l['teacher_response_kl_increase']),
                action_quality_accepted=l['action_quality_accepted'],semantic_metric=l['semantic_metric']) for l in layers]
            with (dest/'compression_action_risks.csv').open('w') as f:
                writer=csv.DictWriter(f,fieldnames=list(action_rows[0]));writer.writeheader();writer.writerows(action_rows)
            fig=Figure(figsize=(13,12));axes=fig.subplots(4,1,sharex=True)
            for ax,key,title,threshold in zip(axes,
                    ('attention_output_error','attention_map_kl','mlp_quantization_error','teacher_response_kl'),
                    ('Attention deletion | relative output error','Attention deletion | attention-map KL',
                     'MLP INT4 | actual relative output error','Joint action | final-model teacher response KL'),
                    (b['settings']['attention_max_output_error'],b['settings']['attention_max_map_kl'],b['settings']['mlp_max_quantization_error'],None)):
                ax.plot(x,[r[key] for r in action_rows],'o-',markersize=3);ax.set(ylabel=key,title=title);ax.grid(alpha=.25)
                if threshold is not None:ax.axhline(threshold,color='red',linestyle='--',label='Action-specific threshold');ax.legend(fontsize=8)
            axes[-1].set_xlabel('Layer');fig.tight_layout();fig.savefig(dest/'compression_action_risks.png',dpi=160)
        precision=[dict(layer=l['layer'],**entry) for l in layers for entry in l.get('precision_allocation',[])]
        if precision:
            with (dest/'precision_allocation.csv').open('w') as f:
                writer=csv.DictWriter(f,fieldnames=list(precision[0]));writer.writeheader();writer.writerows(precision)
            projections=list(dict.fromkeys(row['projection'] for row in precision))
            matrix=np.array([[next(r['int4_weight_count']/r['total_weight_count'] for r in precision
                if r['layer']==index and r['projection']==projection) for index in x] for projection in projections])
            fig=Figure(figsize=(13,6));ax=fig.subplots()
            im=ax.imshow(100*matrix,aspect='auto',vmin=0,vmax=100,cmap='Blues')
            ax.set(yticks=range(len(projections)),yticklabels=projections,xlabel='Layer',title=('Hybrid | BF16 attention / mixed MLP' if b.get('algorithm','').startswith('hybrid_') else 'Full-width BF16 / INT4 | INT4 weight share'))
            fig.colorbar(im,ax=ax,label='Weights stored in INT4 (%)');fig.tight_layout()
            fig.savefig(dest/'precision_allocation.png',dpi=160)
            fig=Figure(figsize=(11,6));ax=fig.subplots()
            for family,label in [('self_attn.','Attention'),('mlp.','MLP')]:
                values=[]
                for index in x:
                    group=[r for r in precision if r['layer']==index and r['projection'].startswith(family)]
                    values.append(100*sum(r['int4_weight_count'] for r in group)/sum(r['total_weight_count'] for r in group))
                ax.plot(x,values,'o-',label=label)
            ax.set(xlabel='Layer',ylabel='Weights stored in INT4 (%)',ylim=(0,100),title=('Hybrid | MLP precision allocation; attention structurally pruned' if b.get('algorithm','').startswith('hybrid_') else 'Adaptive precision allocation | original dimensions preserved'))
            ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(dest/'precision_allocation_by_layer.png',dpi=160)
        fig=Figure(figsize=(9,5));ax=fig.subplots()
        q=b['source_deus']['by_projection'];ax.bar(list('QKVO'),[100*q[p]['removed']/q[p]['original'] for p in 'qkvo'])
        ax.set(ylabel='Executable attention dimensions removed (%)',title='Adaptive attention dimension allocation');fig.tight_layout()
        fig.savefig(dest/'attention_dimension_allocation_by_projection.png',dpi=160)
        fig=Figure(figsize=(9,5));ax=fig.subplots()
        labels=['Original','Compressed'];bottom=np.zeros(2)
        for field,label in [('fixed_bytes','Fixed'),('attention_bytes','Attention'),('mlp_bytes','MLP')]:
            vals=np.array([b['before'][field],b['after'][field]])/2**30
            ax.bar(labels,vals,bottom=bottom,label=label);bottom+=vals
        ax.set(ylabel='Unique tensor storage (GiB)',title='Whole-model budget');ax.legend();fig.tight_layout()
        fig.savefig(dest/'budget_decomposition.png',dpi=160)

    history_file=root/'historical_baselines.json'
    if history_file.exists():
        from .history import plot_comparisons,update
        saved=json.loads(history_file.read_text())
        history=update(root,saved['model'],saved.get('history_run'))
        plot_comparisons(root,runs,history)
