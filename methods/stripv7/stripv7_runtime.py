"""Two-stage pruning of frozen backbone DEUs during and after LoRA training."""
import heapq
import json
from contextlib import contextmanager
from pathlib import Path

import torch
from tqdm.auto import tqdm

from methods.stripv4.stripv4_runtime import TARGETS, FactorizedLinear, evaluate, log_record
from methods.stripv4.stripv4_runtime import make_logger as make_structured_logger
from methods.stripv5.stripv5_runtime import collect_calibration

WARMUP_STEPS = 100


def add_arguments(parser):
    group = parser.add_argument_group('STRIPv7 two-stage pruning')
    group.add_argument('--stripv7_guide_samples', type=int, default=16)
    group.add_argument('--stripv7_search_samples', type=int, default=512)
    group.add_argument('--stripv7_skip_initial_prune', action='store_true',
                       help='Run the matched final-pruning-only control')


def prepare(args):
    if args.action != 'train' or args.adapter_path or args.version in {'statistics', 'gradient'} or args.time:
        raise ValueError('STRIPv7 requires a fresh, complete training run')
    if args.lora_rank != 32 or set(args.target_modules or TARGETS) != set(TARGETS):
        raise ValueError('STRIPv7 requires rank-32 LoRA on Q/K/V/O/Up/Down')
    if min(args.stripv7_guide_samples, args.stripv7_search_samples) < 1:
        raise ValueError('STRIPv7 guide and search sizes must be positive')
    args.target_modules = list(TARGETS)


def make_logger(args):
    return make_structured_logger(args, mode='stripv7')


class TwoStagePruning:
    def __init__(self, model, guide, search, official, args, logger):
        if args.max_train_steps <= WARMUP_STEPS:
            raise ValueError('STRIPv7 training must exceed 100 optimizer updates')
        self.model, self.guide, self.search, self.official = model, guide, search, official
        self.args, self.logger = args, logger
        self.device = next(model.parameters()).device
        self.modules = {name: layer for name, layer in model.named_modules()
                        if hasattr(layer, 'lora_A') and 'LORA' in layer.lora_A}
        expected = {name for name, _ in model.named_modules() if name.rsplit('.', 1)[-1] in TARGETS}
        if not self.modules or self.modules.keys() != expected:
            raise ValueError('STRIPv7 LoRA scope does not match the target projections')
        self.layers = {name: module.base_layer for name, module in self.modules.items()}
        self.active = {name: torch.arange(min(layer.weight.shape)) for name, layer in self.layers.items()}
        self.total = sum(map(len, self.active.values()))
        self.dense_bytes = {name: layer.weight.numel() * layer.weight.element_size()
                            for name, layer in self.layers.items()}
        self.rank_bytes = {name: sum(layer.weight.shape) * layer.weight.element_size()
                           for name, layer in self.layers.items()}
        self.basis = {}
        self.stages = []

    def measure(self, loader, phase, **fields):
        score, predictions = evaluate(self.model, loader, self.device)
        log_record(self.logger, 'evaluation', phase=phase, **fields, **score)
        return score, predictions

    def stage(self, stage, retained, storage, score):
        return dict(stage=stage, retained_deus=retained, retained_fraction=retained / self.total,
                    factor_bytes=storage, **score)

    def calibrate(self):
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.model.requires_grad_(False)
        try:
            records = collect_calibration(self.model, self.modules, self.guide, self.device,
                                          generation=False, label='STRIPv7')
        finally:
            for parameter in trainable:
                parameter.requires_grad_(True)

        scores = {}
        with torch.no_grad():
            for name in tqdm(self.modules, desc='STRIPv7 DEU scoring', unit='matrix'):
                left, right = self.basis[name]
                indices = self.active[name]
                e = torch.zeros(len(indices), device=self.device)
                q = torch.zeros_like(e)
                batches = [(x.to(self.device, torch.float32), g.to(self.device, torch.float32))
                           for x, g in records.pop(name)]
                tokens = sum(len(x) for x, _ in batches)
                for start in range(0, len(indices), 512):
                    span = slice(start, start + 512)
                    h = right[:, indices[span]].to(self.device)
                    l = left[:, indices[span]].to(self.device)
                    norms = l.square().sum(0)
                    for x, gradient in batches:
                        detected = x @ h
                        e[span] += detected.square().sum(0) * norms
                        q[span] += (detected * (gradient @ l)).sum(0).square()
                e /= tokens
                scores[name] = (e / e.sum().clamp_min(1e-30) +
                                q / q.sum().clamp_min(1e-30)).cpu()
        return scores

    def early(self):
        self.model.eval()
        with torch.no_grad():
            for name, layer in tqdm(self.layers.items(), desc='STRIPv7 FP32 SVD', unit='matrix'):
                weight = layer.weight
                driver = {'driver': 'gesvd'} if weight.is_cuda else {}
                u, singular, vh = torch.linalg.svd(weight.float(), full_matrices=False, **driver)
                self.basis[name] = ((u * singular).cpu(), vh.T.contiguous().cpu())
                del u, singular, vh
        scores = {} if self.args.stripv7_skip_initial_prune else self.calibrate()
        baseline, _ = self.measure(self.search, 'early_search_baseline', step=WARMUP_STEPS)
        official, _ = self.measure(self.official, 'early_baseline', step=WARMUP_STEPS)
        storage = sum(self.dense_bytes.values())
        self.stages.append(self.stage('Step 100', self.total, storage, official))
        proposals = []
        for name, score in scores.items():
            indices = score.argsort(stable=True)[:len(score) // 20]
            if len(indices):
                proposals.append((score[indices].sum().item(), name, indices))
        queue = [(name, int(index)) for _, name, indices in sorted(proposals)[:16] for index in indices]
        queue = queue[:self.total // 100]
        backups = {name: self.layers[name].weight.detach().to('cpu', copy=True)
                   for name in {name for name, _ in queue}}
        count = len(queue)
        accepted = False
        try:
            while count:
                removed = {}
                for name, index in queue[:count]:
                    removed.setdefault(name, []).append(index)
                with torch.no_grad():
                    for name, indices in removed.items():
                        left, right = self.basis[name]
                        weight = self.layers[name].weight
                        delta = left[:, indices].to(self.device) @ right[:, indices].to(self.device).T
                        weight.copy_(backups[name].to(self.device, torch.float32) - delta)
                trial, _ = self.measure(self.search, 'early_search', step=WARMUP_STEPS,
                                        removed_deus=count, retained_fraction=1 - count / self.total)
                if trial['accuracy'] >= baseline['accuracy'] - 0.005:
                    for name, indices in removed.items():
                        mask = torch.ones(len(self.active[name]), dtype=torch.bool)
                        mask[indices] = False
                        self.active[name] = self.active[name][mask]
                    accepted = True
                    break
                self.restore_dense(backups)
                count //= 2
        finally:
            if not accepted:
                self.restore_dense(backups)
        retained = sum(map(len, self.active.values()))
        official, _ = self.measure(self.official, 'early_commit', step=WARMUP_STEPS, accepted=accepted,
                                   retained_deus=retained, retained_fraction=retained / self.total)
        self.stages.append(self.stage('After initial prune', retained, storage, official))
        self.model.train()
        self.plot([])

    @torch.no_grad()
    def restore_dense(self, backups):
        for name, value in backups.items():
            self.layers[name].weight.copy_(value)

    def candidates(self, scores):
        """Build nested byte-budget candidates with positive savings for each move."""
        pending = []
        options = {}
        for name, score in scores.items():
            dense, unit = self.dense_bytes[name], self.rank_bytes[name]
            ceiling = min(len(score), (dense - 1) // unit)
            ordered = score.sort(descending=True, stable=True).values
            discarded = torch.cat((ordered.new_zeros(1), ordered.flip(0).cumsum(0)))
            if ceiling < 1:
                continue
            stride = max(1, len(score) // 20)
            options[name] = [ceiling, *range(ceiling - stride, 0, -stride)]
            if options[name][-1] != 1:
                options[name].append(1)

            options[name] = options[name], discarded
        # Heap entries carry the next feasible reduction for one projection.
        def push(name, index, previous_rank, previous_cost):
            widths, losses = options[name]
            width = widths[index]
            saved = previous_cost - self.rank_bytes[name] * width
            damage = float(losses[len(scores[name]) - width] - losses[len(scores[name]) - previous_rank])
            heapq.heappush(pending, (damage / saved, name, index, saved))

        for name in options:
            push(name, 0, len(scores[name]), self.dense_bytes[name])
        total_bytes = sum(self.dense_bytes.values())
        saved, ranks = 0, {}
        for fraction in (0.05, 0.10, 0.20, 0.30, 0.40):
            while pending and saved < fraction * total_bytes:
                _, name, index, delta = heapq.heappop(pending)
                width = options[name][0][index]
                ranks[name] = width
                saved += delta
                if index + 1 < len(options[name][0]):
                    push(name, index + 1, width, width * self.rank_bytes[name])
            if saved >= fraction * total_bytes:
                yield ranks.copy(), total_bytes - saved

    @contextmanager
    def factorized(self, ranks, orders, cache):
        try:
            for name, width in ranks.items():
                if name not in cache:
                    left, right = self.basis[name]
                    indices = orders[name]
                    dtype = self.layers[name].weight.dtype
                    cache[name] = (left[:, indices].to(dtype), right[:, indices].to(dtype))
                left, right = cache[name]
                self.modules[name].base_layer = FactorizedLinear(
                    left[:, :width].contiguous().to(self.device), right[:, :width].contiguous().to(self.device),
                    self.layers[name].bias)
            yield
        finally:
            for name in ranks:
                self.modules[name].base_layer = self.layers[name]

    def finish(self):
        self.model.eval()
        scores = self.calibrate()
        retained = sum(map(len, self.active.values()))
        storage = sum(self.dense_bytes.values())
        baseline, _ = self.measure(self.search, 'final_search_baseline')
        official, baseline_predictions = self.measure(self.official, 'final_baseline')
        self.stages.append(self.stage('Fine-tuning complete', retained, storage, official))
        orders = {name: self.active[name][score.argsort(descending=True, stable=True)]
                  for name, score in scores.items()}
        cache, trials = {}, []
        plans = list(self.candidates(scores))
        max_ranks = {}
        for ranks, _ in plans:
            for name, rank in ranks.items():
                max_ranks.setdefault(name, rank)
        orders = {name: orders[name][:rank] for name, rank in max_ranks.items()}
        for ranks, size in plans:
            count = retained - sum(len(self.active[name]) - rank for name, rank in ranks.items())
            with self.factorized(ranks, orders, cache):
                score, _ = self.measure(self.search, 'final_search', retained_fraction=count / self.total,
                                        factor_bytes=size)
            trials.append((ranks, count, size, score))
        eligible = [i for i, (_, _, _, score) in enumerate(trials)
                    if score['accuracy'] >= baseline['accuracy'] - 0.02]
        selected = min(eligible, key=lambda i: (trials[i][2], -trials[i][3]['accuracy'])) if eligible else None
        curve = [self.stages[-1]]
        final = self.stages[-1].copy()
        predictions = baseline_predictions
        for index, (ranks, count, size, _) in enumerate(trials):
            with self.factorized(ranks, orders, cache):
                score, trial_predictions = self.measure(self.official, 'final_sweep',
                                                        retained_fraction=count / self.total, factor_bytes=size)
            point = self.stage('Final candidate', count, size, score)
            curve.append(point)
            if index == selected:
                final, predictions = point, trial_predictions
        self.stages.append(dict(final, stage='Final model'))
        log_record(self.logger, 'evaluation', phase='pruning', selected=True, **self.stages[-1])
        self.plot(curve)
        logits, targets = predictions
        rows = [dict(id=i, prediction=str(pred), predicted_label=str(pred), reference=str(target),
                     correct=pred == target)
                for i, (pred, target) in enumerate(zip(logits.argmax(-1).tolist(), targets.tolist()))]
        root = Path(self.args.output_dir)
        for filename, content in (
            ('predictions.json', dict(**self.stages[-1], predictions=rows)),
            ('stripv7_metrics.json', dict(initial_deus=self.total, stages=self.stages, final_sweep=curve)),
        ):
            path = root / filename
            temporary = path.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(content, indent=2))
            temporary.replace(path)

    def plot(self, curve):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        figure = Figure(figsize=(12, 5), layout='constrained')
        FigureCanvasAgg(figure)
        stages, sweep = figure.subplots(1, 2)
        for axis, points, x, labels, title in (
            (stages, self.stages, list(range(len(self.stages))),
             [p['stage'] for p in self.stages], 'Training and pruning stages'),
            (sweep, curve, [100 * p['retained_fraction'] for p in curve], None, 'Final pruning trials'),
        ):
            accuracy = [100 * p['accuracy'] for p in points]
            axis.plot(x, accuracy, 'o-', color='#176c8c')
            for xpos, ypos, point in zip(x, accuracy, points):
                axis.annotate(f"{point['retained_fraction']:.2%} kept", (xpos, ypos),
                              xytext=(0, 7), textcoords='offset points', ha='center', fontsize=8)
            if labels:
                axis.set_xticks(x, labels, rotation=15)
            else:
                axis.invert_xaxis()
                axis.set_xlabel('Share of initial DEUs retained (%)')
            axis.set(title=title, ylabel='Full evaluation accuracy (%)')
            axis.margins(x=0.12, y=0.3)
            axis.grid(alpha=0.25)
        if curve:
            final = self.stages[-1]
            sweep.scatter(100 * final['retained_fraction'], 100 * final['accuracy'],
                          marker='D', color='#b34b2a', label='Selected model', zorder=3)
            sweep.legend(frameon=False)
        figure.suptitle(f'{self.args.task_name.upper()} · STRIPv7')
        path = Path(self.args.log_dir) / 'pruning_stages_accuracy.png'
        temporary = path.with_name('.pruning_stages_accuracy.tmp.png')
        figure.savefig(temporary, dpi=170)
        temporary.replace(path)
