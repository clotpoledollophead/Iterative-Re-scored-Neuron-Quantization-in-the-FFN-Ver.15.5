"""Joint backbone compression after ordinary LoRA training."""
import json
import logging
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from methods.stripv4.stripv4_runtime import TARGETS, FactorizedLinear, evaluate, log_record


def add_arguments(parser):
    group = parser.add_argument_group('STRIPv5 joint backbone pruning')
    group.add_argument('--stripv5_guide_samples', type=int, default=16)
    group.add_argument('--stripv5_search_samples', type=int, default=512)
    group.add_argument('--stripv5_verify_samples', type=int, default=128)
    group.add_argument('--stripv5_max_accuracy_drop', type=float, default=0.02)
    group.add_argument('--stripv5_basis_trials', type=int, default=8,
                       help='Number of sensitive matrices tested for local basis swaps')
    group.add_argument('--stripv5_search_steps', type=int, default=32,
                       help='Maximum joint rank-search evaluations')
    group.add_argument('--stripv5_block_size', type=int, default=64)
    group.add_argument('--stripv5_activation_only', action='store_true',
                       help='Run the calibration-score ablation')


def prepare(args):
    if args.action != 'train' or args.version in {'statistics', 'gradient'} or args.time:
        raise ValueError('STRIPv5 requires a complete train-mode experiment')
    if args.lora_rank != 32 or set(args.target_modules or TARGETS) != set(TARGETS):
        raise ValueError('STRIPv5 requires rank-32 LoRA on all Q/K/V/O/Up/Down projections')
    args.target_modules = list(TARGETS)
    if min(args.stripv5_guide_samples, args.stripv5_search_samples, args.stripv5_verify_samples,
           args.stripv5_search_steps, args.stripv5_block_size) < 1:
        raise ValueError('STRIPv5 sample counts, rank-search steps, and block size must be positive')
    if args.stripv5_basis_trials < 0 or not 0 <= args.stripv5_max_accuracy_drop <= 1:
        raise ValueError('Invalid STRIPv5 basis trial count or accuracy tolerance')


def make_logger(args):
    logger = logging.getLogger('stripv5')
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    handler = logging.FileHandler(Path(args.log_dir) / 'logging_stripv5.log')
    handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
    logger.addHandler(handler)
    return logger


def collect_calibration(model, modules, loader, device, generation, *, label="STRIPv5"):
    records = {name: [] for name in modules}
    handles = []
    mask = None

    for name, module in modules.items():
        def capture(layer, inputs, output, name=name):
            active = mask
            x = inputs[0].detach()[active].cpu()

            def record(gradient):
                records[name].append((x, gradient.detach()[active].cpu()))

            output.register_hook(record)

        handles.append(module.base_layer.register_forward_hook(capture))

    # An embedding output starts the activation graph while every weight stays frozen.
    handles.append(model.get_input_embeddings().register_forward_hook(
        lambda layer, inputs, output: output.requires_grad_(True)))
    try:
        with torch.enable_grad():
            for batch in tqdm(loader, desc=f'{label} sensitivity calibration', unit='example'):
                batch = {key: value.to(device) for key, value in batch.items() if torch.is_tensor(value)}
                if batch['input_ids'].shape[0] != 1:
                    raise ValueError(f'{label} calibration requires one example per batch')
                mask = batch['attention_mask'].bool()
                if generation and not (batch['labels'][:, 1:] != -100).any():
                    continue
                model(**batch, use_cache=False).loss.backward()
    finally:
        for handle in handles:
            handle.remove()
    if any(not samples for samples in records.values()):
        raise ValueError(f'{label} calibration did not capture every target projection')
    return records


@torch.no_grad()
def build_factors(module, weight, records, kind, args, ceiling=None):
    matrix = weight.float()
    driver = {'driver': 'gesvd'} if weight.is_cuda else {}
    u, singular, vh = torch.linalg.svd(matrix, full_matrices=False, **driver)
    del matrix
    if ceiling is None:
        # Use the standard numerical-rank tolerance for the FP32 decomposition.
        rank = int((singular > singular[0] * max(weight.shape) * torch.finfo(singular.dtype).eps).sum())
        ceiling = min(rank - 1, (weight.numel() - 1) // sum(weight.shape))
    if ceiling < 1:
        raise ValueError(f'No smaller positive-rank factorization exists for {tuple(weight.shape)}')

    detectors = vh.T.contiguous()
    effectors = u * singular
    if kind == 'random':
        generator = torch.Generator().manual_seed(args.seed)
        for block, effect in zip(detectors.split(args.stripv5_block_size, dim=1),
                                 effectors.split(args.stripv5_block_size, dim=1)):
            width = block.shape[1]
            samples = torch.randn(width, width, generator=generator).to(weight.device)
            q, r = torch.linalg.qr(samples)
            rotation = q * r.diag().sign()
            block.copy_(block @ rotation)
            effect.copy_(effect @ rotation)
    elif kind == 'local_lora':
        block = detectors[:, :args.stripv5_block_size]
        a = module.lora_A['LORA'].weight.float()
        b = module.lora_B['LORA'].weight.float()
        _, rb = torch.linalg.qr(b)
        _, values, right = torch.linalg.svd(rb @ (a @ block), full_matrices=False)
        tolerance = values[0] * max(a.shape) * torch.finfo(values.dtype).eps
        count = min(4, int((values > tolerance).sum()))
        if count:
            rotation = torch.linalg.qr(right[:count].T, mode='complete')[0]
            block.copy_(block @ rotation)
            effect = effectors[:, :block.size(1)]
            effect.copy_(effect @ rotation)
    activation = torch.zeros(detectors.size(1), device=weight.device)
    sensitivity = torch.zeros_like(activation)
    tokens = 0
    for x, gradient in records:
        tokens += len(x)
        x = x.to(weight.device, torch.float32)
        gradient = gradient.to(weight.device, torch.float32)
        for start in range(0, len(activation), 512):
            span = slice(start, start + 512)
            detected = x @ detectors[:, span]
            activation[span] += detected.square().sum(0)
            sensitivity[span] += (detected * (gradient @ effectors[:, span])).sum(0).square()
    energy = activation * effectors.square().sum(0) / tokens
    scores = energy / energy.sum().clamp_min(1e-30)
    if not args.stripv5_activation_only:
        scores += sensitivity / sensitivity.sum().clamp_min(1e-30)
    order = scores.argsort(descending=True, stable=True)
    indices = order[:ceiling]
    return (effectors[:, indices].to(device='cpu', dtype=weight.dtype),
            detectors[:, indices].to(device='cpu', dtype=weight.dtype),
            scores[order].cpu().tolist(), indices.cpu().tolist())


def plot_curve(points, task, directory, label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    points = sorted(points, key=lambda point: point['factor_bytes'])
    figure, axis = plt.subplots()
    axis.plot([point['factor_bytes'] / 2**20 for point in points],
              [100 * point['accuracy'] for point in points], marker='o')
    axis.set(xlabel='Target backbone storage (MiB)', ylabel=f'{label} (%)', title=task)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(Path(directory) / 'retention_accuracy.png')
    plt.close(figure)


def run(model, guide_loader, eval_loader, args, logger, *, search_loader, verify_loader,
        evaluator=evaluate, generation=False, accuracy_label='Evaluation accuracy', labeled_search_loader=None):
    model.eval().requires_grad_(False)
    device = next(model.parameters()).device
    modules = {name: module for name, module in model.named_modules()
               if hasattr(module, 'lora_A') and len(module.lora_A)}
    expected = {name for name, _ in model.named_modules() if name.rsplit('.', 1)[-1] in TARGETS}
    if (not modules or set(modules) != expected or
            {name.rsplit('.', 1)[-1] for name in modules} != set(TARGETS) or
            any(set(module.lora_A) != {'LORA'} or module.lora_A['LORA'].weight.size(0) != 32
                for module in modules.values())):
        raise ValueError('STRIPv5 requires a rank-32 LoRA adapter on every target projection')
    originals = {name: module.base_layer for name, module in modules.items()}
    byte_per_rank = {name: sum(layer.weight.shape) * layer.weight.element_size()
                     for name, layer in originals.items()}
    dense_bytes = sum(layer.weight.numel() * layer.weight.element_size() for layer in originals.values())
    adapter_bytes = sum(p.numel() * p.element_size() for module in modules.values()
                        for adapter in (module.lora_A, module.lora_B) for p in adapter.parameters())
    unique_parameters = sum(p.numel() * p.element_size() for p in model.parameters())
    log_record(logger, 'hyperparameters', verified_target_count=len(modules), svd_dtype='float32',
               actual_guide_samples=len(guide_loader.dataset), actual_search_samples=len(search_loader.dataset),
               actual_verify_samples=len(verify_loader.dataset),
               dense_target_bytes=dense_bytes, adapter_bytes=adapter_bytes, model_parameter_bytes=unique_parameters)

    @torch.no_grad()
    def response_loss(loader):
        loss, examples = 0.0, 0
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            labels = batch['labels'][:, 1:]
            tokens = (labels != -100).sum(dim=1)
            valid = int((tokens > 0).sum())
            if not valid:
                continue
            logits = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'],
                           use_cache=False).logits[:, :-1]
            token_loss = F.cross_entropy(logits.float().transpose(1, 2), labels,
                                         ignore_index=-100, reduction='none')
            loss += (token_loss.sum(dim=1) / tokens.clamp_min(1)).sum().item()
            examples += valid
        if not examples:
            raise ValueError('STRIPv5 search requires labeled response tokens')
        return loss / examples

    def measure(loader, phase, **metadata):
        score, predictions = evaluator(model, loader, device)
        if not generation:
            logits, labels = predictions
            score['loss'] = F.cross_entropy(logits, labels).item()
            if args.task_name == 'boolq':
                recalls = [(logits.argmax(-1)[labels == label] == label).float().mean().item()
                           for label in (0, 1) if (labels == label).any()]
                if len(recalls) == 2:
                    score.update(label_recalls=recalls, balanced_accuracy=sum(recalls) / 2)
        elif loader is search_loader and labeled_search_loader is not None:
            score['loss'] = response_loss(labeled_search_loader)
        log_record(logger, 'evaluation', phase=phase, **metadata, **score)
        return score, predictions

    search_baseline, _ = measure(search_loader, 'search_baseline')
    verify_baseline, _ = measure(verify_loader, 'verification_baseline')
    calibration = collect_calibration(model, modules, guide_loader, device, generation)
    factors = {}
    bases = dict.fromkeys(modules, 'native')
    for name in tqdm(modules, desc='STRIPv5 FP32 SVD', unit='matrix'):
        factors[name] = build_factors(modules[name], originals[name].weight, calibration[name], 'native', args)
    ceiling = {name: factors[name][0].shape[1] for name in modules}
    ranks = ceiling.copy()
    tolerance = args.stripv5_max_accuracy_drop
    installed = {}

    def install(widths):
        for name, rank in widths.items():
            left, right, _, _ = factors[name]
            key = (bases[name], rank)
            if installed.get(name) != key:
                modules[name].base_layer = FactorizedLinear(
                    left[:, :rank].contiguous().to(device), right[:, :rank].contiguous().to(device),
                    originals[name].bias)
                installed[name] = key

    def cost(widths):
        return sum(rank * byte_per_rank[name] for name, rank in widths.items())

    def assess(widths, loader, phase, **metadata):
        install(widths)
        return measure(loader, phase, factor_bytes=cost(widths), pruned_matrices=len(widths), **metadata)

    def quality(score):
        return score['accuracy'], -score.get('loss', 0.0)

    def passes(score, baseline):
        return score['accuracy'] >= baseline['accuracy'] - tolerance

    try:
        score, _ = assess(ranks, search_loader, 'search_ceiling')
        sensitive = sorted(modules, key=lambda name: sum(factors[name][2][ranks[name]:]), reverse=True)
        for name in tqdm(sensitive[:args.stripv5_basis_trials], desc='STRIPv5 basis search', unit='matrix'):
            best_factors, best_basis = factors[name], bases[name]
            for basis in ('random', 'local_lora'):
                factors[name] = build_factors(modules[name], originals[name].weight, calibration[name], basis, args,
                                              ceiling[name])
                bases[name] = basis
                trial, _ = assess(ranks, search_loader, 'search_basis', module=name, basis=basis)
                if quality(trial) > quality(score):
                    score, best_factors, best_basis = trial, factors[name], basis
            factors[name], bases[name] = best_factors, best_basis
            install(ranks)
        del calibration

        # Search along nested rank prefixes, cheapest estimated damage per byte first.
        frontier = [(ranks.copy(), score)]
        steps = 0
        blocked = set()

        def reduction(name):
            return max(1, ranks[name] - max(1, ceiling[name] // 20))

        while steps < args.stripv5_search_steps:
            moves = [name for name, rank in ranks.items() if rank > 1 and (name, rank) not in blocked]
            moves.sort(key=lambda name: sum(factors[name][2][reduction(name):ranks[name]]) /
                       ((ranks[name] - reduction(name)) * byte_per_rank[name]))
            if not moves:
                break
            count = min(16, len(moves))
            while count and steps < args.stripv5_search_steps:
                trial_ranks = ranks | {name: reduction(name) for name in moves[:count]}
                steps += 1
                trial, _ = assess(trial_ranks, search_loader, 'search_rank', step=steps, changed=count)
                if passes(trial, search_baseline) or quality(trial) >= quality(score):
                    ranks, score = trial_ranks, trial
                    frontier.append((ranks.copy(), score))
                    break
                if count == 1:
                    blocked.add((moves[0], ranks[moves[0]]))
                count //= 2

        # Trade bytes between a sensitive recipient and several low-cost donors.
        recipients = sorted((name for name in ranks if ranks[name] < ceiling[name]),
                            key=lambda name: factors[name][2][ranks[name]] / byte_per_rank[name], reverse=True)
        for name in recipients[:4]:
            width = min(ceiling[name], ranks[name] + max(1, ceiling[name] // 20))
            donors = [other for other in ranks if other != name and ranks[other] > 1]
            donors.sort(key=lambda other: factors[other][2][ranks[other] - 1] / byte_per_rank[other])
            proposal = ranks | {name: width}
            needed = (width - ranks[name]) * byte_per_rank[name]
            for donor in donors:
                count = min(ranks[donor] - 1, math.ceil(needed / byte_per_rank[donor]))
                proposal[donor] -= count
                needed -= count * byte_per_rank[donor]
                if needed <= 0:
                    break
            if needed <= 0:
                trial, _ = assess(proposal, search_loader, 'search_reallocation', restored_module=name)
                if quality(trial) > quality(score):
                    ranks, score = proposal, trial
                    frontier.append((ranks.copy(), score))

        verified = []
        ordered = sorted(frontier, key=lambda row: (not passes(row[1], search_baseline), cost(row[0]),
                                                    -row[1]['accuracy']))
        selected = None
        for widths, search_score in ordered:
            verification, _ = assess(widths, verify_loader, 'verification')
            verified.append((widths, verification))
            if passes(search_score, search_baseline) and passes(verification, verify_baseline):
                selected = (widths, verification)
                break
        quality_passed = selected is not None
        widths, verification = selected or max(verified, key=lambda row: (quality(row[1]), -cost(row[0])))

        for name, layer in originals.items():
            modules[name].base_layer = layer
        installed.clear()
        baseline, _ = measure(eval_loader, 'baseline', factor_bytes=dense_bytes)
        baseline['factor_bytes'] = dense_bytes
        result, (predictions, targets) = assess(widths, eval_loader, 'pruning', selected=True,
                                               quality_passed=quality_passed)
        chosen = dict(**result, factor_bytes=cost(widths), pruned_matrices=len(widths), retained_widths=widths,
                      bases=bases, quality_passed=quality_passed, verification=verification)
        rows = predictions if generation else [
            dict(id=index, prediction=str(pred), predicted_label=str(pred), reference=str(target),
                 correct=pred == target)
            for index, (pred, target) in enumerate(zip(predictions.argmax(-1).tolist(), targets.tolist()))]
        root = Path(args.output_dir)
        temporary = root / 'predictions.json.tmp'
        temporary.write_text(json.dumps(dict(**chosen, predictions=rows), indent=2))
        temporary.replace(root / 'predictions.json')

        curve = [baseline.copy(), dict(**result, factor_bytes=cost(widths))]
        seen = {tuple(widths.values())}
        selected_fraction = cost(widths) / cost(ceiling)
        for percent in range(100, 0, -5):
            fraction = percent / 100
            if fraction <= selected_fraction:
                sweep = {name: max(1, math.floor(rank * fraction / selected_fraction))
                         for name, rank in widths.items()}
            else:
                progress = (fraction - selected_fraction) / (1 - selected_fraction)
                sweep = {name: rank + int((ceiling[name] - rank) * progress)
                         for name, rank in widths.items()}
            key = tuple(sweep.values())
            if key in seen:
                continue
            seen.add(key)
            storage = cost(sweep)
            score, _ = assess(sweep, eval_loader, 'retention_sweep', percent_of_rank_ceiling=percent)
            curve.append(dict(**score, factor_bytes=storage, percent_of_rank_ceiling=percent))
        plot_curve(curve, args.task_name, args.log_dir, accuracy_label)
        metrics = dict(baseline=baseline, selected=chosen, search_baseline=search_baseline,
                       verification_baseline=verify_baseline, retention_sweep=curve,
                       factorized_model_parameter_bytes=unique_parameters - dense_bytes + cost(widths),
                       adapter_bytes=adapter_bytes)
        (root / 'stripv5_metrics.json').write_text(json.dumps(metrics, indent=2))
    finally:
        for name, layer in originals.items():
            modules[name].base_layer = layer
