"""Rank profile of v15.5 neuron maps.

For each finished target of one calibration task, sort every layer's neurons by the
last-round score (low first) and measure how often each rank range ended up 1-bit.
If the score order never changed across rounds the curve would be a step: 1 up to the
per-layer count k, then 0. The gap to that step shows early nested choices that the
final-round score no longer ranks low.
"""
import argparse, json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600']  # validated default categorical slots 1-4
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'


def load(run, family, task):
    out = {}
    for path in sorted((ROOT / 'outputs' / family / 'Qwen3-4B' / task).glob(f'save_*/{run}_*/neuron_map.npz')):
        z = np.load(path)
        if 'last_round_score' not in z:
            continue
        out[float(path.parent.parent.name[5:])] = (z['lowbit_mask'].astype(bool), z['last_round_score'])
    return out


def profile(mask, score, bin_width):
    width = mask.shape[1]
    sorted_mask = np.take_along_axis(mask, np.argsort(score, axis=1, kind='stable'), 1)
    edges = np.arange(0, width + bin_width, bin_width).clip(max=width)
    frac = np.array([sorted_mask[:, a:b].mean() for a, b in zip(edges[:-1], edges[1:])])
    centers = (edges[:-1] + edges[1:]) / 2
    k = int(mask.sum(1)[0])
    clean = np.array([np.argmin(r) if not r.all() else width for r in sorted_mask])
    return centers, frac, k, clean


def style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--family', default='stripv15_5_1bit')
    p.add_argument('--task', default='arcc')
    p.add_argument('--bin', type=int, default=256)
    args = p.parse_args()

    data = load(args.run, args.family, args.task)
    if not data:
        raise SystemExit('no neuron maps with last_round_score')
    dest = ROOT / 'docs' / 'reports' / 'figures' / f'{args.run}_audit'
    dest.mkdir(parents=True, exist_ok=True)

    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw=dict(width_ratios=[3, 2]))
    summary = {}
    for (saving, (mask, score)), color in zip(sorted(data.items()), COLORS):
        x, y, k, clean = profile(mask, score, args.bin)
        width = mask.shape[1]
        summary[f'{saving:g}'] = dict(k=k, bin_width=args.bin, rank_bin_center=x.tolist(), lowbit_fraction=y.tolist(),
                                      clean_prefix_per_layer=clean.astype(int).tolist(),
                                      clean_prefix_over_k=(clean / k).round(4).tolist(),
                                      lowbit_fraction_above_k=float(np.take_along_axis(
                                          mask, np.argsort(score, 1, kind='stable'), 1)[:, k:].mean()))
        # ideal step for this saving: thin dashed, same hue
        a.plot([0, k, k, width], [1, 1, 0, 0], color=color, linewidth=1, linestyle=(0, (3, 3)), alpha=0.7)
        a.plot(x, y, color=color, linewidth=2, label=f'saving {saving:g} (k = {k})')
        layers = np.arange(len(clean))
        b.plot(layers, clean / k, color=color, linewidth=2, marker='o', markersize=4,
               markeredgecolor='white', markeredgewidth=1, label=f'saving {saving:g}')

    a.set_xlim(0, width)
    a.set_ylim(-0.02, 1.04)
    a.set_xlabel('Neuron rank within layer by final-round score (low score first)', color=INK, fontsize=10)
    a.set_ylabel('Fraction of neurons that are 1-bit (mean over 36 layers)', color=INK, fontsize=10)
    a.set_title(f'{args.task}: 1-bit fraction by final-round score rank (bins of {args.bin})',
                color=INK, fontsize=11, loc='left')
    a.text(0.99, 0.90, 'dashed = step expected if the score order never changed',
           transform=a.transAxes, ha='right', va='top', color=INK2, fontsize=9)
    a.legend(frameon=False, fontsize=9, loc='lower left', labelcolor=INK)
    style(a)

    b.set_ylim(0, 1.05)
    b.set_xlim(-0.5, len(clean) - 0.5)
    b.set_xlabel('Layer', color=INK, fontsize=10)
    b.set_ylabel('Clean 1-bit prefix / k', color=INK, fontsize=10)
    b.set_title('Lowest-score ranks that are all 1-bit, as a share of k\n(1.0 = final order fully explains the selection)',
                color=INK, fontsize=11, loc='left')
    b.legend(frameon=False, fontsize=9, loc='lower center', labelcolor=INK)
    style(b)

    fig.suptitle(f'{args.run}', color=INK2, fontsize=9, x=0.01, ha='left')
    fig.tight_layout()
    png = dest / f'rank_profile_{args.task}.png'
    fig.savefig(png, dpi=160, facecolor='white')
    (dest / f'rank_profile_{args.task}.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(png)
    for s, v in summary.items():
        c = np.array(v['clean_prefix_over_k'])
        print(s, 'k', v['k'], 'lowbit above k', round(v['lowbit_fraction_above_k'], 3),
              'clean/k min', c.min().round(3), 'median', np.median(c).round(3), 'layers==1', int((c >= 1).sum()))


if __name__ == '__main__':
    main()
