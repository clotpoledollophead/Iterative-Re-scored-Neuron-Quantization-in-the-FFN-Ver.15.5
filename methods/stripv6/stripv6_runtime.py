"""Cumulative backbone DEU pruning in cohorts of sixteen matrices."""
import json
import math
import csv
import io
import textwrap
import hashlib
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from methods.stripv4.stripv4_runtime import BASES, TARGETS, FactorizedLinear, collect_guide, evaluate, log_record, make_logger as make_structured_logger, rotate


COHORT_SIZE = 16
RETENTION_PERCENTAGES = tuple(range(95, 0, -5))


def add_arguments(parser):
    group = parser.add_argument_group('STRIPv6 cumulative backbone pruning')
    group.add_argument('--stripv6_guide_samples', type=int, default=16)
    group.add_argument('--stripv6_search_samples', type=int, default=512)
    group.add_argument('--stripv6_verify_samples', type=int, default=128)
    group.add_argument('--stripv6_bases', choices=BASES, nargs='+', default=['native'])
    group.add_argument('--stripv6_block_size', type=int, default=64)
    group.add_argument('--stripv6_align_rank', type=int, default=32)


def prepare(args):
    if args.action != 'train' or args.version in {'statistics', 'gradient'} or args.time:
        raise ValueError('STRIPv6 requires a complete train-mode experiment')
    if args.lora_rank != 32 or set(args.target_modules or TARGETS) != set(TARGETS):
        raise ValueError('STRIPv6 requires rank-32 LoRA on all Q/K/V/O/Up/Down projections')
    if min(args.stripv6_guide_samples, args.stripv6_search_samples, args.stripv6_verify_samples,
           args.stripv6_block_size, args.stripv6_align_rank) < 1:
        raise ValueError('STRIPv6 sample counts, block size, and alignment rank must be positive')
    args.target_modules = list(TARGETS)
    args.stripv6_bases = list(dict.fromkeys(['native', *args.stripv6_bases]))


def make_logger(args):
    return make_structured_logger(args, mode='stripv6')


def retained_rank(directions, percent):
    return max(1, directions * percent // 100)


def energy(detectors, norms, inputs):
    activity = torch.zeros_like(norms)
    count = 0
    for batch in inputs:
        x = batch.to(device=detectors.device, dtype=torch.float32)
        activity += (x @ detectors).square().sum(dim=0)
        count += len(x)
    if not count:
        raise ValueError('STRIPv6 guide needs non-padding activations for every target matrix')
    return activity * norms.square() / count


def reading_guide(figure, lines):
    """Reserve a separate footer so explanations never overlap the plot or legend."""
    width, height = figure.get_size_inches()
    bullets = [line for note in lines for line in textwrap.wrap(note, width=int(width * 11))]
    footer = 0.38 + 0.26 * len(bullets)
    total = height + footer
    figure.set_size_inches(width, total)
    figure.set_layout_engine('constrained', rect=(0, footer / total, 1, 1 - footer / total))
    for index, line in enumerate(bullets):
        figure.text(0.035, (footer - 0.18 - 0.26 * index) / total,
                    f'•  {line}', fontsize=10, va='top', ha='left')


def save_progress(points, rounds, args):
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    mix = []
    for row in rounds:
        counts = row['projection_counts']
        total = sum(counts.values())
        item = dict(round=row['round'], newly_selected_matrices=total)
        for kind in TARGETS:
            item[f'{kind}_count'] = counts.get(kind, 0)
            item[f'{kind}_share'] = counts.get(kind, 0) / total
        mix.append(item)
    contents = {'curve_points.json': json.dumps(points, indent=2),
                'round_details.json': json.dumps(rounds, indent=2)}
    for filename, rows in (('curve_points.csv', points), ('projection_mix.csv', mix)):
        if rows:
            stream = io.StringIO()
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            contents[filename] = stream.getvalue()
    for filename, content in contents.items():
        path = root / filename
        temporary = path.with_name('.' + filename + '.tmp')
        temporary.write_text(content + '\n')
        temporary.replace(path)
    report = [f'# Native {args.mode} pruning', '',
              f'Model: `{args.model_name_or_path}`. Dataset: `{args.task_name}`.', '',
              f'Adaptation: {points[0].get("adaptation", "lora")}. No adaptation is refitted during pruning.', '',
              f'Evaluation metric: {points[0].get("evaluation_metric", "Evaluation accuracy")}.', '',
              f'Input format: `{getattr(args, "reasoning_input_format", "native")}`. '
              f'Every curve point evaluates all {points[0]["samples"]:,} rows of the supplied labeled evaluation split. '
              'Validation splits retain their original names; they are not renamed test. '
              f'Search ({points[0].get("search_samples", args.stripv6_search_samples)}) and verification '
              f'({points[0].get("verify_samples", args.stripv6_verify_samples)}) '
              'examples come from training and are not curve points.', '',
              f'Completed pruning rounds: {len(rounds)}. Latest accuracy: {points[-1]["accuracy"]:.6f}.', '',
              f'![Full evaluation accuracy]({(Path(args.log_dir) / "cumulative_pruning_accuracy.png").resolve()})', '',
              f'![Newly selected projection shares]({(Path(args.log_dir) / "pruning_projection_mix.png").resolve()})', '',
              'The accuracy x-axis counts cumulative selected matrices. Retention annotations describe only '
              'the new cohort in that round. The stacked bars count newly selected matrices by projection type, '
              'not parameter bytes or DEU counts. Each bar sums to 100%.', '',
              'Raw data: `curve_points.csv`, `projection_mix.csv`, and `round_details.json`. '
              'Retention search uses the original STRIPv6 rule. Matrix order: ' +
              ('increasing layer, Q > K > V > O > Up > Down, one matrix per round.'
               if points[0].get('pruning_order') == 'layer_forward' else 'energy-ranked cohorts of sixteen.')]
    (root / 'report.md').write_text('\n'.join(report) + '\n')


def plot_rounds(points, task, log_dir, accuracy_label):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    matrices = [row['pruned_matrices'] for row in points]
    accuracies = [row['accuracy'] * 100 for row in points]
    figure = Figure(figsize=(12, 5))
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.plot(matrices, accuracies, 'o-', color='tab:blue',
              label=f'Full labeled evaluation split: N={points[0]["samples"]:,}')
    tick_stride = max(1, math.ceil(len(points) / 16))
    ticks = list(dict.fromkeys(matrices[::tick_stride] + matrices[-1:]))
    for index, (row, accuracy) in enumerate(zip(points, accuracies)):
        if index % tick_stride and index != len(points) - 1:
            continue
        axis.annotate(f"{row['retention_percent']}%", (row['pruned_matrices'], accuracy),
                      xytext=(0, 8), textcoords='offset points', ha='center', fontsize=7)
    source_split = points[0].get('source_split', 'evaluation')
    model_label = points[0].get('model', '').split('/')[-1]
    is_generation = points[0].get('evaluation_kind') == 'generation'
    axis.set(xlabel='Cumulative projection matrices processed by STRIPv6',
             ylabel=f'{accuracy_label} (%)' if is_generation else 'Full-split classification accuracy (%)',
             title=f'{model_label} | {task.upper()} | complete {source_split} split', xticks=ticks)
    axis.set_ylim(max(0, min(accuracies) - 5), min(100, max(accuracies) + 5))
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    reading_guide(figure, [
        'Each blue point is a NEW evaluation of every labeled example in the same complete split. No search/verification subset accuracy is plotted.',
        ('X counts processed matrices: one per round, layer 0 to the last, Q > K > V > O > Up > Down. X=0 is the unpruned ' if points[0].get('pruning_order') == 'layer_forward' else 'X counts processed Q/K/V/O/Up/Down backbone matrices: sixteen per round, except the final smaller cohort. X=0 is the trained, unpruned ') + ('frozen LM with pure prompt' if points[0].get('adaptation') == 'pure_prompt' else 'soft-prompt' if points[0].get('adaptation') == 'soft_prompt' else 'LoRA') + ' baseline.',
        f'Y is {accuracy_label.lower()} in percent. All points use the same complete ordered evaluation dataset.',
        'Text above selected points is the retained DEU-rank percentage for the cohort added in that round, not cumulative model retention or parameter-byte compression.',
        f'Source split is {source_split}; tasks without public labeled test answers use their complete labeled validation split. This dataset has {points[0]["samples"]:,} examples.',
        ('All original LM weights are frozen. Answers are scored with the pretrained LM head; no LoRA, learned prompt, classifier training, or recovery is used.' if points[0].get('adaptation') == 'pure_prompt' else
        ('The learned soft prompt stays active; backbone weights remain frozen. The reasoning classifier head is trained; the NLG LM head is frozen.' if points[0].get('adaptation') == 'soft_prompt' else
        ('The LM head and rank-32 LoRA remain active. Decoding is greedy; MBPP uses Python AST exact match, not execution pass@1.'
         if is_generation else 'The classifier head and rank-32 LoRA remain active.'))) +
        ' The original STRIPv6 search algorithm is unchanged; processed factors can occupy more bytes than dense weights.'])
    destination = Path(log_dir) / 'cumulative_pruning_accuracy.png'
    temporary = destination.with_name('.cumulative_pruning_accuracy.tmp.png')
    figure.savefig(temporary, dpi=170)
    temporary.replace(destination)


def plot_projection_mix(rounds, task, log_dir):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    labels = {'q_proj': 'Query (Q)', 'k_proj': 'Key (K)', 'v_proj': 'Value (V)',
              'o_proj': 'Attention output (O)', 'up_proj': 'MLP Up', 'down_proj': 'MLP Down'}
    numbers = [row['round'] for row in rounds]
    totals = [sum(row['projection_counts'].values()) for row in rounds]
    bottoms = [0.0] * len(rounds)
    figure = Figure(figsize=(12, 5))
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for kind, label in labels.items():
        shares = [row['projection_counts'].get(kind, 0) / total for row, total in zip(rounds, totals)]
        axis.bar(numbers, shares, bottom=bottoms, label=label)
        bottoms = [bottom + share for bottom, share in zip(bottoms, shares)]
    model_label = rounds[0].get('model', '').split('/')[-1] if rounds else ''
    tick_stride = max(1, math.ceil(len(numbers) / 16))
    ticks = list(dict.fromkeys(numbers[::tick_stride] + numbers[-1:]))
    axis.set(title=f'{model_label} | {task.upper()} | processed projections per round',
             xlabel='Pruning round (1 = first cohort)', ylabel='Fraction of newly processed matrices',
             xticks=ticks, ylim=(0, 1))
    axis.legend(ncols=3, fontsize=8)
    reading_guide(figure, [
        'Each bar describes only the newly processed cohort in that round. X is pruning round; Y is the matrix-count fraction (0 to 1).',
        'Colored segments are matrix counts divided by cohort size; each bar sums to 1 (100%).',
        'Query (Q), Key (K), Value (V), Attention output (O) are attention projections; MLP Up/Down are expansion/contraction projections.',
        ('This variant processes ONE matrix per round: layers in increasing order, then Q > K > V > O > Up > Down. Each bar has one color.'
         if rounds and rounds[0].get('pruning_order') == 'layer_forward' else
         'The gate is not pruned. This plot describes scope, not accuracy or parameter savings.')])
    destination = Path(log_dir) / 'pruning_projection_mix.png'
    temporary = destination.with_name('.pruning_projection_mix.tmp.png')
    figure.savefig(temporary, dpi=170)
    temporary.replace(destination)


@torch.no_grad()
def run(model, guide_loader, eval_loader, args, logger, *, search_loader, verify_loader,
        evaluator=evaluate, generation=False, accuracy_label='Evaluation accuracy', layer_order=False):
    model.eval().requires_grad_(False)
    device = next(model.parameters()).device
    if args.mode == 'stripv6_prompt' or getattr(args, 'stripv6_layer_prompt_only', False):
        from methods.stripv6.stripv6_prompt_runtime import projection_modules
        modules = projection_modules(model)
    else:
        modules = {name: module for name, module in model.named_modules()
                   if hasattr(module, 'lora_A') and len(module.lora_A)}
        expected = {name for name, _ in model.named_modules() if name.rsplit('.', 1)[-1] in TARGETS}
        if (not modules or set(modules) != expected or
                {name.rsplit('.', 1)[-1] for name in modules} != set(TARGETS) or
                any(set(m.lora_A) != {'LORA'} or m.lora_A['LORA'].weight.shape[0] != 32
                    or m.fan_in_fan_out or m.merged or m.disable_adapters
                    or m.active_adapters != ['LORA'] or m.lora_B['LORA'].bias is not None
                    for m in modules.values())):
            raise ValueError('STRIPv6 requires only rank-32 LoRA on every target projection')
    originals = {name: module.base_layer for name, module in modules.items()}
    if any(min(layer.weight.shape) < 2 for layer in originals.values()):
        raise ValueError('STRIPv6 requires at least two directions per target matrix')
    cohort_size = 1 if layer_order else COHORT_SIZE
    if layer_order:
        from methods.stripv6.stripv6_layer_runtime import forward_key
        for name in modules:
            forward_key(name)  # Validate all names before evaluating or changing any weights.
    remaining = modules.copy()
    dense = {name: layer.weight.numel() * layer.weight.element_size()
             for name, layer in originals.items()}
    bytes_per_rank = {name: sum(layer.weight.shape) * layer.weight.element_size()
                      for name, layer in originals.items()}
    storage = sum(dense.values())
    log_record(logger, 'hyperparameters', verified_target_count=len(modules), cohort_size=cohort_size,
               actual_guide_samples=len(guide_loader.dataset), actual_search_samples=len(search_loader.dataset),
               actual_verify_samples=len(verify_loader.dataset), svd_dtype='float32', decomposition='backbone_only')

    def measure(loader, phase, **metadata):
        score, predictions = evaluator(model, loader, device)
        if not generation:
            logits, targets = predictions
            score['loss'] = F.cross_entropy(logits, targets).item()
        if loader is eval_loader and score['samples'] != len(eval_loader.dataset):
            raise ValueError(f'Incomplete full evaluation: {score["samples"]} / {len(eval_loader.dataset)}')
        log_record(logger, 'evaluation', phase=phase, **metadata, **score)
        return score, predictions

    intact, _ = measure(eval_loader, 'baseline', pruned_matrices=0, factor_bytes=storage)
    search, _ = measure(search_loader, 'search_baseline', pruned_matrices=0)
    verify, _ = measure(verify_loader, 'verification_baseline', pruned_matrices=0)
    provenance = dict(model=args.model_name_or_path,
                      pruning_order='layer_forward' if layer_order else 'energy_cohorts',
                      cohort_size=cohort_size, mode=args.mode,
                      adaptation=('pure_prompt' if getattr(args, 'stripv6_layer_prompt_only', False) else
                                  'soft_prompt' if args.mode == 'stripv6_prompt' else 'lora'),
                      source_split='test' if args.task_name in ('arcc', 'arce', 'obqa', 'gsm8k', 'mbpp') else 'validation',
                      evaluation_kind='generation' if generation else 'classification',
                      evaluation_metric=accuracy_label,
                      search_samples=len(search_loader.dataset), verify_samples=len(verify_loader.dataset))
    if getattr(args, 'validation_file', None):
        provenance['evaluation_file_sha256'] = hashlib.sha256(Path(args.validation_file).read_bytes()).hexdigest()
    points = [dict(round=0, pruned_matrices=0, retention_percent=100, factor_bytes=storage, **provenance, **intact)]
    rounds = []
    plot_rounds(points, args.task_name, args.log_dir, accuracy_label)
    save_progress(points, rounds, args)
    native = {}
    # Cache the FP32 right basis on the host, then reuse it as guide activations change.
    for name in tqdm(modules, desc='STRIPv6 FP32 SVD', unit='matrix'):
        weight = originals[name].weight
        driver = {'driver': 'gesvd'} if weight.is_cuda else {}
        u, singular, vh = torch.linalg.svd(weight.float(), full_matrices=False, **driver)
        native[name] = (vh.T.contiguous().cpu(), singular.cpu())
        del u, singular, vh

    def install(cohort, factors, widths):
        for name in cohort:
            left, right = factors[name]
            width = widths[name]
            modules[name].base_layer = FactorizedLinear(
                left[:, :width].contiguous(), right[:, :width].contiguous(), originals[name].bias)

    def restore(names):
        for name in names:
            modules[name].base_layer = originals[name]

    try:
        for round_number in range(1, math.ceil(len(modules) / cohort_size) + 1):
            if layer_order:
                cohort = [min(remaining, key=forward_key)]
                candidates = {name: remaining[name] for name in cohort}
            else:
                candidates = remaining
            guide = collect_guide(model, candidates, guide_loader, device)
            ranking = {}
            native_order = {}
            for name in tqdm(candidates, desc=f'STRIPv6 round {round_number} guide ranking', unit='matrix'):
                detectors, singular = native[name]
                scores = energy(detectors.to(device), singular.to(device), guide[name])
                order = scores.argsort(descending=True, stable=True)
                width = retained_rank(len(order), 50)
                ranking[name] = (scores[order[width:]].sum() / scores.sum().clamp_min(1e-30)).item()
                native_order[name] = order
            if not layer_order:
                cohort = sorted(remaining, key=lambda name: (ranking[name], name))[:cohort_size]
            cumulative = len(modules) - len(remaining) + len(cohort)
            trials = []
            best_key = None
            best = None
            prior_accuracy = search['accuracy']
            log_record(logger, 'evaluation', phase='round_reference', round=round_number,
                       retention_percent=100, pruned_matrices=cumulative - len(cohort),
                       **search)
            for basis in args.stripv6_bases:
                factors = {}
                for name in cohort:
                    detectors = native[name][0].to(device)
                    weight = originals[name].weight.float()
                    if basis == 'native':
                        order = native_order[name]
                        right = detectors[:, order[:retained_rank(len(order), max(RETENTION_PERCENTAGES))]]
                        left = weight @ right
                    else:
                        generator = torch.Generator().manual_seed(args.seed)
                        rotated, _ = rotate(detectors, modules[name], basis, args.stripv6_block_size,
                                            args.stripv6_align_rank, generator)
                        effectors = weight @ rotated
                        scores = energy(rotated, effectors.norm(dim=0), guide[name])
                        order = scores.argsort(descending=True, stable=True)
                        indices = order[:retained_rank(len(order), max(RETENTION_PERCENTAGES))]
                        left, right = effectors[:, indices], rotated[:, indices]
                        del rotated, effectors
                    dtype = originals[name].weight.dtype
                    factors[name] = left.to(dtype), right.to(dtype)
                    del weight
                for percent in tqdm(RETENTION_PERCENTAGES, desc=f'STRIPv6 round {round_number} {basis}', unit='trial'):
                    widths = {name: retained_rank(len(native_order[name]), percent) for name in cohort}
                    trial_storage = storage + sum(widths[name] * bytes_per_rank[name] - dense[name]
                                                  for name in cohort)
                    try:
                        install(cohort, factors, widths)
                        metadata = dict(round=round_number, basis=basis, retention_percent=percent,
                                        pruned_matrices=cumulative,
                                        factor_bytes=trial_storage)
                        score, trial_predictions = evaluator(model, search_loader, device)
                        if not generation:
                            logits, targets = trial_predictions
                            score['loss'] = F.cross_entropy(logits, targets).item()
                        trial = dict(**metadata, **score, accuracy_delta=score['accuracy'] - prior_accuracy)
                        log_record(logger, 'evaluation', phase='search_ratio', round=round_number,
                                   basis=basis, retention_percent=percent, pruned_matrices=cumulative,
                                   accuracy=score['accuracy'])
                        trials.append(trial)
                        key = (-score['accuracy'], trial_storage, score.get('loss', 0.0))
                        if best_key is None or key < best_key:
                            best_key = key
                            best = trial, score, factors, widths
                    finally:
                        restore(cohort)
                del factors
            winner, search, factors, widths = best
            install(cohort, factors, widths)
            del best, factors, guide, native_order
            storage = winner['factor_bytes']
            for name in cohort:
                del remaining[name], native[name]
            verify, _ = measure(verify_loader, 'round_commit', round=round_number,
                                pruned_matrices=cumulative,
                                basis=winner['basis'], retention_percent=winner['retention_percent'],
                                factor_bytes=storage)
            is_final = not remaining
            final, predictions = measure(
                eval_loader, 'pruning' if is_final else 'round_evaluation',
                round=round_number, pruned_matrices=cumulative, factor_bytes=storage,
                retention_percent=winner['retention_percent'], selected=is_final)
            points.append(dict(round=round_number, pruned_matrices=cumulative, factor_bytes=storage,
                               retention_percent=winner['retention_percent'], **provenance, **final))
            projection_counts = Counter(name.rsplit('.', 1)[-1] for name in cohort)
            rounds.append(dict(round=round_number, selected=winner, verification=verify,
                               evaluation=final, trials=trials, selected_modules=list(cohort),
                               projection_counts=dict(projection_counts), model=args.model_name_or_path,
                               pruning_order=provenance['pruning_order']))
            plot_projection_mix(rounds, args.task_name, args.log_dir)
            plot_rounds(points, args.task_name, args.log_dir, accuracy_label)
            save_progress(points, rounds, args)

        if not generation:
            logits, targets = predictions
            predictions = [dict(id=index, prediction=str(pred), predicted_label=str(pred),
                                reference=str(target), correct=pred == target)
                           for index, (pred, target) in enumerate(zip(logits.argmax(-1).tolist(), targets.tolist()))]
        else:
            predictions, _ = predictions
        root = Path(args.output_dir)
        selected = dict(**final, pruned_matrices=len(modules), factor_bytes=storage)
        for filename, content in (
            ('predictions.json', dict(**selected, predictions=predictions)),
            ('stripv6_metrics.json', dict(mode=args.mode, adaptation=provenance['adaptation'], baseline=intact, selected=selected, rounds=rounds,
                                         cumulative_pruning=points)),
        ):
            path = root / filename
            temporary = path.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(content, indent=2))
            temporary.replace(path)
    finally:
        restore(modules)
