"""English allocation diagnostics for each completed V15.2 student."""
from pathlib import Path
import numpy as np

def plot_allocation(result,scores,directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    rows=result['layers'];x=np.arange(len(rows));fig,axes=plt.subplots(3,2,figsize=(14,12))
    initial=[row['initial_lowbit_count'] for row in rows];final=[row['lowbit_count'] for row in rows]
    axes[0,0].bar(x-.2,initial,.4,label='Global initialization');axes[0,0].bar(x+.2,final,.4,label='After KL repair');axes[0,0].legend();axes[0,0].set_title('Low-bit neuron counts')
    axes[0,1].plot(x,[a/(a+row['bf16_count']) for a,row in zip(final,rows)],marker='.');axes[0,1].set_title('Final low-bit neuron fraction')
    axes[1,0].plot(x,[row['raw_task_mass'] for row in rows],label='Task');axes[1,0].plot(x,[row['raw_deu_mass'] for row in rows],label='DEU');axes[1,0].set_yscale('symlog',linthresh=1e-25);axes[1,0].set_title('Raw score mass by layer');axes[1,0].legend()
    axes[1,1].bar(x,[row['selected_score_mass'] for row in rows]);axes[1,1].set_title('Selected globally normalized score mass')
    axes[2,0].bar(x,[row['relative_error'] for row in rows]);axes[2,0].axhline(.05,color='r',linestyle='--',label='Diagnostic threshold');axes[2,0].set_title('Final relative MLP output error');axes[2,0].legend()
    data=[np.log10(np.maximum(row['score'].numpy(),1e-300)) for row in scores]
    axes[2,1].boxplot(data,showfliers=False);axes[2,1].set_title('Global channel score distributions (log10)')
    for axis in axes.flat:axis.set_xlabel('Layer index');axis.grid(alpha=.2)
    fig.suptitle(f"V15.2 INT{result['settings']['bits']}; requested storage saving {result['settings']['savings']:.2f}");fig.tight_layout();fig.savefig(directory/'allocation.png',dpi=160);plt.close(fig)
    lines=['# Initial and final layer allocation','','| Layer | Initial low-bit neurons | Final low-bit neurons | BF16 neurons | Relative output error |','| --- | --- | --- | --- | --- |']
    lines += [f"| {r['layer']} | {r['initial_lowbit_count']} | {r['lowbit_count']} | {r['bf16_count']} | {r['relative_error']:.6g} |" for r in rows]
    lines += ['','![Layer allocation and score diagnostics](allocation.png)']
    (directory/'allocation.md').write_text('\n'.join(lines)+'\n')
