"""Single-panel ARC-C final counts; per-layer compression remains uniform."""
def plot_allocation(result,directory):
    from pathlib import Path
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    rows=result['layers'];x=[r['layer'] for r in rows];counts=[r['lowbit_count'] for r in rows];width=rows[0]['lowbit_count']+rows[0]['bf16_count']
    fig=Figure(figsize=(17,6.4),layout='constrained');ax=fig.subplots();bars=ax.bar(x,counts,color='#3477B8',label='Final low-bit neuron count')
    for bar,n in zip(bars,counts):ax.annotate(f'{n:,}',(bar.get_x()+bar.get_width()/2,n),xytext=(0,5),textcoords='offset points',ha='center',rotation=90,fontsize=8)
    ax.axhline(width,color='#777777',linestyle=':',label=f'Original width: {width:,}');ax.set(xlabel='Decoder layer index (zero-based)',ylabel='MLP neurons assigned to low-bit',ylim=(0,width*1.15));ax.set_xticks(x);ax.grid(axis='y',alpha=.2);ax.legend()
    ax.secondary_yaxis('right',functions=(lambda n:n*100/width,lambda p:p*width/100)).set_ylabel('Fraction of layer MLP neurons (%)')
    fig.suptitle(f"V15.5 | ARC-C | INT{result['settings']['bits']} | {result['settings']['savings']:.0%} whole-model saving target\nUniform layer counts; {result['importance_refreshes']} current-model importance refresh rounds")
    fig.savefig(directory/'allocation.png',dpi=180);fig.savefig(directory/'allocation.pdf');(directory/'allocation.md').write_text('# V15.5 ARC-C layerwise quantization\n\n![Recorded final counts](allocation.png)\n')
