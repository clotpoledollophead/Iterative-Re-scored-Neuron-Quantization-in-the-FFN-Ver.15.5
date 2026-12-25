"""Reasoning experiments with LoRA-guided rotations of backbone factors."""
import json
import math
from pathlib import Path

import torch
from tqdm import tqdm

from core.strip_common import FactorizedLinear, collect_guide, evaluate, log_record, make_logger, margins


TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'up_proj', 'down_proj')
BASES = ('native', 'random', 'lora')


def add_arguments(parser):
    group = parser.add_argument_group('STRIPv4 backbone pruning')
    group.add_argument('--stripv4_align_rank', type=int, default=32)
    group.add_argument('--stripv4_block_size', type=int, default=64)
    group.add_argument('--stripv4_guide_samples', type=int, default=16)
    group.add_argument('--stripv4_search_samples', type=int, default=64)
    group.add_argument('--stripv4_max_accuracy_drop', type=float, default=0.02)
    group.add_argument('--stripv4_keep_ratios', type=float, nargs='+', default=[0.25, 0.4])
    group.add_argument('--stripv4_probe_count', type=int, default=4)
    group.add_argument('--stripv4_bases', choices=BASES, nargs='+', default=list(BASES))


def prepare(args):
    if args.action != 'train' or args.version in {'statistics', 'gradient'} or args.time:
        raise ValueError('STRIPv4 requires a complete train-mode experiment')
    if args.stripv4_align_rank < 1 or args.stripv4_block_size < 1 or args.stripv4_guide_samples < 1:
        raise ValueError('STRIPv4 block size and guide size must be positive')
    if not all(0 < ratio < 1 for ratio in args.stripv4_keep_ratios):
        raise ValueError('STRIPv4 keep ratios must lie in (0, 1)')
    if args.stripv4_search_samples < 1 or not 0 <= args.stripv4_max_accuracy_drop <= 1:
        raise ValueError('Invalid STRIPv4 search size or accuracy tolerance')
    if args.stripv4_probe_count < 0:
        raise ValueError('STRIPv4 probe count cannot be negative')
    args.stripv4_bases = list(dict.fromkeys(args.stripv4_bases))
    args.stripv4_keep_ratios = list(dict.fromkeys(args.stripv4_keep_ratios))
    args.target_modules = args.target_modules or list(TARGETS)
    if not set(args.target_modules) <= set(TARGETS):
        raise ValueError('STRIPv4 targets must be Q/K/V/O/Up/Down projections')


def rotate(detectors, module, mode, block_size, align_rank, generator):
    if mode == 'native':
        return detectors, None
    rotated = detectors.clone()
    if mode == 'lora':
        a = module.lora_A['LORA'].weight.detach().float()
        b = module.lora_B['LORA'].weight.detach().float()
        _, r_b = torch.linalg.qr(b)
        q_a, r_a = torch.linalg.qr(a.T)
        _, singular, vh = torch.linalg.svd(r_b @ r_a.T, full_matrices=False)
        tolerance = singular[0] * max(a.shape[1], b.shape[0]) * torch.finfo(singular.dtype).eps
        count = min(align_rank, int((singular > tolerance).sum()))
        anchors = q_a @ vh[:count].T
        # Each reflector fixes the previously aligned columns.
        for index in range(count):
            tail = rotated[:, index:]
            difference = tail[:, 0] - anchors[:, index]
            direction = difference / difference.norm().clamp_min(1e-6)
            rotated[:, index:] = tail - 2 * direction[:, None] * (direction @ tail)
        return rotated, anchors

    for start in range(0, detectors.shape[1], block_size):
        section = slice(start, start + block_size)
        width = detectors[:, section].shape[1]
        samples = torch.randn(width, width, generator=generator).to(detectors.device)
        rotation, triangular = torch.linalg.qr(samples)
        rotated[:, section] = detectors[:, section] @ (rotation * triangular.diag().sign())
    return rotated, None


@torch.no_grad()
def candidates(modules, guide, args):
    sweep_ratios = tuple(percent / 100 for percent in range(95, 0, -5))
    ratios = tuple(dict.fromkeys((*args.stripv4_keep_ratios, *sweep_ratios)))
    variants = {(kind, ratio): {} for kind in args.stripv4_bases for ratio in ratios}
    details = []
    probes = {kind: [] for kind in args.stripv4_bases}
    for name, module in tqdm(modules.items(), desc='STRIPv4 factorization', unit='matrix'):
        weight = module.base_layer.weight
        driver = {'driver': 'gesvd'} if weight.is_cuda else {}
        # Wide matrices need the full input basis, including the native nullspace.
        _, _, vh = torch.linalg.svd(weight.float(), full_matrices=weight.shape[1] > weight.shape[0], **driver)
        detectors = vh.T
        generator = torch.Generator().manual_seed(args.seed)
        for kind in args.stripv4_bases:
            h_factor, anchors = rotate(detectors, module, kind, args.stripv4_block_size,
                                       args.stripv4_align_rank, generator)
            l_factor = weight.float() @ h_factor
            activation_energy = torch.zeros(h_factor.shape[1], device=weight.device)
            token_count = 0
            for inputs in guide[name]:
                x = inputs.to(weight.device, torch.float32)
                activation_energy += (x @ h_factor).square().sum(0)
                token_count += len(x)
            detector_rms = (activation_energy / token_count).sqrt()
            effector_norm = l_factor.norm(dim=0)
            scores = detector_rms * effector_norm
            anchor_error = ((h_factor[:, :anchors.shape[1]] - anchors).norm(dim=0).max().item()
                            if anchors is not None and anchors.shape[1] else None)
            alignment = module.scaling['LORA'] * (
                (l_factor.T @ module.lora_B['LORA'].weight.float()) *
                (module.lora_A['LORA'].weight.float() @ h_factor).T
            ).sum(1)
            for index in scores.abs().topk(min(args.stripv4_probe_count, len(scores))).indices.tolist():
                probe = (abs(scores[index].item()), name, index, l_factor[:, index].cpu(),
                         h_factor[:, index].cpu())
                probes[kind].append(probe)
            probes[kind] = sorted(probes[kind], key=lambda item: item[0], reverse=True)[:args.stripv4_probe_count]
            order = scores.argsort(descending=True, stable=True)
            reconstruction = (l_factor @ h_factor.T - weight.float()).norm() / weight.float().norm().clamp_min(1e-12)
            details.append(dict(module=name, basis=kind, relative_reconstruction_error=reconstruction.item(),
                                deu_score=scores.cpu().tolist(), detector_rms=detector_rms.cpu().tolist(),
                                effector_norm=effector_norm.cpu().tolist(), anchor_error=anchor_error,
                                signed_lora_overlap=alignment.cpu().tolist()))
            max_width = max(1, math.floor(min(weight.shape) * max(ratios)))
            indices = order[:max_width]
            stored_left = l_factor[:, indices].to(device='cpu', dtype=weight.dtype)
            stored_right = h_factor[:, indices].to(device='cpu', dtype=weight.dtype)
            for ratio in ratios:
                width = max(1, math.floor(min(weight.shape) * ratio))
                variants[kind, ratio][name] = (stored_left[:, :width], stored_right[:, :width])
        guide.pop(name)
    return variants, details, probes, sweep_ratios


def plot_retention_curve(points, task, destination, *, ylabel='Evaluation accuracy (%)'):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 5), layout='constrained')
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for basis in dict.fromkeys(point['basis'] for point in points):
        curve = [point for point in points if point['basis'] == basis]
        axis.plot([100 * point['keep_ratio'] for point in curve],
                  [100 * point['accuracy'] for point in curve], marker='o')
    axis.set(xlim=(101, 4), xticks=range(100, 0, -5), ylim=(0, 100),
             xlabel='Components retained per target matrix (%)',
             ylabel=ylabel, title=f'{task.upper()} — STRIPv4 retention sweep')
    if len(points) == 1:
        axis.annotate('Dense model selected; no matrices to sweep',
                      xy=(100, 100 * points[0]['accuracy']), xytext=(10, 0),
                      textcoords='offset points', va='center')
    axis.grid(alpha=0.3)
    figure.savefig(destination, dpi=180)


def run(model, guide_loader, eval_loader, args, logger, *, search_loader, evaluator=evaluate, generation=False,
        accuracy_label="Evaluation accuracy"):
    model.eval().requires_grad_(False)
    device = next(model.parameters()).device
    modules = {name: module for name, module in model.named_modules()
               if hasattr(module, 'lora_A') and 'LORA' in module.lora_A}
    if not modules:
        raise ValueError('STRIPv4 requires trained LoRA projections')
    root = Path(args.output_dir)
    log_record(logger, 'hyperparameters', verified_target_count=len(modules),
               guide_samples=len(guide_loader.dataset), svd_dtype='float32')
    print('STRIPv4 evaluating intact LoRA model', flush=True)
    baseline, (reference, targets) = evaluator(model, eval_loader, device)
    search_baseline, _ = evaluator(model, search_loader, device)
    log_record(logger, 'evaluation', phase='search_baseline', step=0, **search_baseline)
    log_record(logger, 'evaluation', phase='baseline', step=0, **baseline)
    guide = collect_guide(model, modules, guide_loader, device)
    variants, details, probes, sweep_ratios = candidates(modules, guide, args)
    probe_metric = 'accuracy' if generation else 'margin'
    ablations = []
    if args.stripv4_probe_count:
        guide_baseline, _ = evaluator(model, guide_loader, device)
        log_record(logger, 'evaluation', phase='guide_baseline', **guide_baseline)
        for kind, entries in probes.items():
            for _, name, index, left, right in entries:
                layer = modules[name].base_layer
                left, right = left.to(device), right.to(device)

                def remove_component(_, inputs, output):
                    write = (inputs[0].float() @ right).unsqueeze(-1) * left
                    return (output.float() - write).to(output.dtype)

                handle = layer.register_forward_hook(remove_component)
                try:
                    score, _ = evaluator(model, guide_loader, device)
                finally:
                    handle.remove()
                ablations.append(dict(basis=kind, module=name, index=index,
                                      metric=probe_metric, guide_score_drop=guide_baseline[probe_metric] - score[probe_metric]))
                log_record(logger, 'evaluation', phase='guide_probe', basis=kind, module=name,
                           component=index, **score, guide_score_drop=ablations[-1]['guide_score_drop'], probe_metric=probe_metric)
    originals = {name: module.base_layer for name, module in modules.items()}
    results = []
    dense_scalars = sum(layer.weight.numel() for layer in originals.values())
    selected = dict(accuracy=baseline['accuracy'], phase='baseline', step=0, basis='dense')
    selected_logits = reference
    selected_key = (dense_scalars, -search_baseline['accuracy'])
    print('STRIPv4 screening pruning candidates on the search split', flush=True)
    step = 0
    selected_factors = {}
    for kind in args.stripv4_bases:
        for ratio in args.stripv4_keep_ratios:
            factors = variants[kind, ratio]
            component_rows = {row['module']: row for row in details if row['basis'] == kind}

            def removed_energy_fraction(name):
                scores = sorted(component_rows[name]['deu_score'], reverse=True)
                width = factors[name][0].shape[1]
                total = sum(value**2 for value in scores)
                return sum(value**2 for value in scores[width:]) / max(total, 1e-30)

            ordered = sorted(factors, key=removed_energy_fraction)
            ordered = [name for name in ordered if sum(t.numel() for t in factors[name]) <
                       originals[name].weight.numel()]
            widths = sorted({1, 4, 16, 64, len(ordered)} & set(range(1, len(ordered) + 1)))
            for count in widths:
                step += 1
                subset = {name: factors[name] for name in ordered[:count]}
                try:
                    for name, (left, right) in subset.items():
                        modules[name].base_layer = FactorizedLinear(
                            left.to(device), right.to(device), originals[name].bias)
                    score, _ = evaluator(model, search_loader, device)
                finally:
                    for name in subset:
                        modules[name].base_layer = originals[name]
                cost = dense_scalars + sum(
                    l.numel() + h.numel() - originals[name].weight.numel()
                    for name, (l, h) in subset.items())
                accepted = score['accuracy'] >= search_baseline['accuracy'] - args.stripv4_max_accuracy_drop
                result = dict(basis=kind, keep_ratio=ratio, **score, eligible=accepted,
                              backbone_factor_scalars=cost,
                              retained_widths={name: left.shape[1] for name, (left, _) in subset.items()})
                results.append(result)
                log_record(logger, 'evaluation', phase='search', step=step, **result)
                print(f'STRIPv4 {kind} {ratio:.0%}, {count} matrices: search accuracy {score["accuracy"]:.2%}', flush=True)
                key = (cost, -score['accuracy'])
                if accepted and key < selected_key:
                    selected_key = key
                    selected_factors = subset
                    selected = dict(phase='pruning', step=step, basis=kind, keep_ratio=ratio,
                                    pruned_matrices=count)

    if selected['phase'] == 'pruning':
        factors = selected_factors
        try:
            for name, (left, right) in factors.items():
                modules[name].base_layer = FactorizedLinear(
                    left.to(device), right.to(device), originals[name].bias)
            score, (selected_logits, _) = evaluator(model, eval_loader, device, reference)
        finally:
            for name, layer in originals.items():
                modules[name].base_layer = layer
        selected['accuracy'] = score['accuracy']
        if 'margin' in score:
            selected['margin'] = score['margin']
    elif 'margin' in baseline:
        selected['margin'] = baseline['margin']

    rows = selected_logits if generation else [dict(id=index, prediction=str(pred), predicted_label=str(pred),
                 reference=str(target), correct=pred == target)
            for index, (pred, target) in enumerate(zip(selected_logits.argmax(-1).tolist(), targets.tolist()))]
    temporary = root / 'predictions.json.tmp'
    temporary.write_text(json.dumps(dict(**selected, predictions=rows), indent=2))
    temporary.replace(root / 'predictions.json')
    log_record(logger, 'evaluation', selected=True, **selected)
    kind = selected['basis']
    matrix_names = tuple(selected_factors)
    curve = [dict(basis=kind, keep_ratio=1.0, pruned_matrices=0, **baseline)]
    log_record(logger, 'evaluation', phase='retention_sweep', **curve[0])
    if matrix_names:
        selected_ratio = selected['keep_ratio']
        for ratio in sorted({*sweep_ratios, selected_ratio}, reverse=True):
            is_selected_ratio = ratio == selected_ratio
            if is_selected_ratio:
                score = {key: selected[key] for key in ('accuracy', 'margin') if key in selected}
                score['samples'] = baseline['samples']
            else:
                try:
                    for name in matrix_names:
                        left, right = variants[kind, ratio][name]
                        modules[name].base_layer = FactorizedLinear(
                            left.to(device), right.to(device), originals[name].bias)
                    score, _ = evaluator(model, eval_loader, device)
                finally:
                    for name in matrix_names:
                        modules[name].base_layer = originals[name]
            curve.append(dict(basis=kind, keep_ratio=ratio, pruned_matrices=len(matrix_names),
                              selected_ratio=is_selected_ratio, **score))
            log_record(logger, 'evaluation', phase='retention_sweep', **curve[-1])
            print(f'STRIPv4 {kind} retention {ratio:.0%}: {score["accuracy"]:.2%}', flush=True)
    plot_retention_curve(curve, args.task_name, Path(args.log_dir) / 'retention_accuracy.png',
                         ylabel=f"{accuracy_label} (%)")
    metrics = dict(baseline=baseline, search_baseline=search_baseline, selected=selected,
                   dense_target_scalars=dense_scalars, variants=results, guide_ablations=ablations, retention_sweep=curve)
    (root / 'stripv4_metrics.json').write_text(json.dumps(metrics, indent=2))
