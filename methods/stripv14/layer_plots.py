"""Human-readable layer dimensions: structural deletion versus precision conversion."""
import csv
from pathlib import Path
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


def dimension_rows(budget):
    rows=[]
    for l in sorted(budget.get('layers',[]),key=lambda l:l['layer']):
        if 'mlp_int4_channels' not in l:continue
        orig=l['original_head_dim'];q=l['score_dim'];v=l['value_dim']
        h=l['original_q_heads'];kv=l['original_kv_heads'];m=l['mlp_original_width'];ret=l['mlp_width'];n=l['mlp_int4_channels']
        d=l.get('residual_hidden_size')
        if d is None:
            gate=next((p for p in l.get('precision_allocation',[]) if p['projection']=='mlp.gate_proj'),None)
            if gate:d=gate['total_weight_count']//m
        rows.append(dict(layer=l['layer'],q_heads=h,kv_heads=kv,original_head_dim=orig,
            qk_head_dim=q,qk_removed_head_dims=orig-q,vo_head_dim=v,vo_removed_head_dims=orig-v,
            q_original_output_dim=h*orig,q_output_dim=h*q,q_removed_output_dims=h*(orig-q),
            k_original_output_dim=kv*orig,k_output_dim=kv*q,k_removed_output_dims=kv*(orig-q),
            v_original_output_dim=kv*orig,v_output_dim=kv*v,v_removed_output_dims=kv*(orig-v),
            o_original_input_dim=h*orig,o_input_dim=h*v,o_removed_input_dims=h*(orig-v),
            residual_hidden_dim=d,o_output_dim=d,
            mlp_original_dim=m,mlp_retained_dim=ret,mlp_removed_dims=m-ret,
            mlp_bf16_channels=ret-n,mlp_int4_channels=n,
            attention_saved_bytes=l.get('attention_saved_bytes'),mlp_saved_bytes=l.get('mlp_saved_bytes')))
    return rows


def plot_layer_dimensions(budget,directory):
    rows=dimension_rows(budget)
    if not rows:return []
    dest=Path(directory);dest.mkdir(parents=True,exist_ok=True)
    with (dest/'layer_compression.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    x=[r['layer'] for r in rows]
    def draw(ax,columns,ylabel,title):
        for key,label,style in columns:ax.plot(x,[r[key] for r in rows],style,label=label,markersize=3)
        ax.set(ylabel=ylabel,title=title);ax.grid(alpha=.25);ax.legend(fontsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=12));ax.set_ylim(bottom=0)
    head=[('original_head_dim','Original per head','k--'),('qk_head_dim','Q/K retained per head','o-'),('vo_head_dim','V / O input retained per head','s-')]
    removed=[('qk_removed_head_dims','Q/K removed per head','o-'),('vo_removed_head_dims','V / O input removed per head','s-')]
    mlp=[('mlp_original_dim','Original channels','k--'),('mlp_retained_dim','Total retained channels','.-'),
        ('mlp_bf16_channels','BF16 channels','o-'),('mlp_int4_channels','INT4 channels','s-')]
    fig=Figure(figsize=(13,10));axes=fig.subplots(3,1,sharex=True)
    draw(axes[0],head,'Dimensions / head','Attention | Retained dimensions')
    draw(axes[1],removed,'Dimensions / head','Attention | Removed dimensions')
    draw(axes[2],mlp,'Intermediate channels','MLP | Precision conversion preserves channels')
    axes[-1].set_xlabel('Layer (zero-based)');fig.tight_layout();fig.savefig(dest/'layer_compression_dimensions.png',dpi=160)
    fig=Figure(figsize=(14,11));axes=fig.subplots(3,1,sharex=True)
    draw(axes[0],head,'Dimensions / head','Attention | Original and retained per-head dimensions')
    draw(axes[1],[('q_original_output_dim','Original Q output','k--'),('q_output_dim','Q output','o-'),
        ('k_original_output_dim','Original K/V output','--'),('k_output_dim','K output','s-'),('v_output_dim','V output','^-'),
        ('o_input_dim','O input','d-')],'Total dimensions','Attention | Projection output / input dimensions')
    draw(axes[2],[('q_removed_output_dims','Q output removed','o-'),('k_removed_output_dims','K output removed','s-'),
        ('v_removed_output_dims','V output removed','^-'),('o_removed_input_dims','O input removed','d-')],
        'Total dimensions','Attention | Removed projection dimensions; O output remains residual width')
    axes[-1].set_xlabel('Layer (zero-based)');fig.tight_layout();fig.savefig(dest/'attention_dimensions_by_layer.png',dpi=160)
    fig=Figure(figsize=(13,8));axes=fig.subplots(2,1,sharex=True)
    draw(axes[0],mlp,'Intermediate channels','MLP | Original / retained / BF16 / INT4 channel counts')
    draw(axes[1],[('mlp_removed_dims','Structurally removed channels','o-'),('mlp_int4_channels','Channels converted to INT4','s-')],
        'Intermediate channels','MLP | Quantized channels are retained, not deleted')
    axes[-1].set_xlabel('Layer (zero-based)');fig.tight_layout();fig.savefig(dest/'mlp_dimensions_by_layer.png',dpi=160)
    if all(r['attention_saved_bytes'] is not None and r['mlp_saved_bytes'] is not None for r in rows):
        fig=Figure(figsize=(12,6));ax=fig.subplots()
        for key,label in [('attention_saved_bytes','Attention structural pruning'),('mlp_saved_bytes','MLP INT4')]:
            ax.plot(x,[r[key]/2**20 for r in rows],'o-',markersize=3,label=label)
        ax.set(xlabel='Layer (zero-based)',ylabel='Weight storage saved (MiB)',title='Layerwise weight storage savings')
        ax.grid(alpha=.25);ax.legend();ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=12))
        fig.tight_layout();fig.savefig(dest/'layer_storage_savings.png',dpi=160)
    return rows
