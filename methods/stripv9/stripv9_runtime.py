"""STRIPv9 shared-exponent Gate/Up/Down calibration and LoRA recovery."""
import importlib.util
import json
import math
from pathlib import Path

import torch
from torch import nn
from tqdm.auto import tqdm

from core.strip_common import evaluate, log_record as structured_record
from core.strip_common import make_logger as structured_logger
from methods.stripv9.stripv9_packed import PackedLinear, PackedLoRA
from methods.stripv8.stripv8_runtime import storage_bytes, weight_footprint, collect_ffn, adapter_output, benchmark
import methods.stripv8.stripv8_runtime as shared

ATTENTION = ('q_proj', 'k_proj', 'v_proj', 'o_proj')
TARGETS = (*ATTENTION, 'up_proj', 'down_proj')
FFN = ('gate_proj', 'up_proj', 'down_proj')
CLIPS = (1.0, 0.995, 0.99, 0.98, 0.95)


def add_arguments(parser):
    group = parser.add_argument_group('STRIPv9 packed FFN')
    group.add_argument('--stripv9_guide_samples', type=int, default=16)
    group.add_argument('--stripv9_search_samples', type=int, default=512)
    group.add_argument('--stripv9_calibration_tokens', type=int, default=2048)
    group.add_argument('--stripv9_backend', choices=('auto', 'reference', 'triton'), default='auto')
    group.add_argument('--stripv9_recovery_steps', type=int, default=100)
    group.add_argument('--stripv9_recovery_rank', type=int, default=0)
    group.add_argument('--stripv9_recovery_lr', type=float, default=2e-5)
    group.add_argument('--stripv9_reconstruction_weight', type=float, default=0.0)
    group.add_argument('--stripv9_no_joint_clipping', action='store_true')
    group.add_argument('--stripv9_scores_only', action='store_true')


def prepare(args):
    if args.action != 'train' or args.adapter_path or args.version in {'statistics', 'gradient'} or args.time:
        raise ValueError('STRIPv9 requires a fresh training run')
    if args.lora_rank not in (16, 32) or set(args.target_modules or TARGETS) != set(TARGETS):
        raise ValueError('STRIPv9 requires rank-16 or rank-32 LoRA on Q/K/V/O/Up/Down')
    if min(args.stripv9_guide_samples, args.stripv9_search_samples, args.stripv9_calibration_tokens) < 1:
        raise ValueError('STRIPv9 guide, search, and calibration sizes must be positive')
    if (min(args.stripv9_recovery_steps, args.stripv9_recovery_rank, args.stripv9_reconstruction_weight) < 0
            or not args.stripv9_recovery_lr > 0):
        raise ValueError('Invalid STRIPv9 recovery configuration')
    args.target_modules = list(TARGETS)


def make_logger(args):
    logger = structured_logger(args, mode='stripv9')
    logger.stripv9_score_task = args.task_name if args.stripv9_scores_only else None
    return logger


def log_record(logger, event_type, **fields):
    task = getattr(logger, 'stripv9_score_task', None)
    if task is None:
        structured_record(logger, event_type, **fields)
    elif event_type in ('evaluation', 'compression', 'planned_compression'):
        record = fields
        if event_type == 'evaluation':
            record = {key: fields[key] for key in ('phase', 'step', 'accuracy')
                      if key in fields}
        structured_record(logger, event_type, **record)
        print('STRIPV8_SCORE ' + json.dumps(dict(task=task, type=event_type, **record)), flush=True)


def log_planned_compression(model, args, logger):
    """Count deployed weights and bytes using shapes, before any optimizer step."""
    baseline = weight_footprint(model)
    packed_bytes = dense_ffn_bytes = ffn_values = recovery_values = recovery_bytes = 0
    for name, module in model.named_modules():
        kind = name.rsplit('.', 1)[-1]
        if kind not in FFN:
            continue
        weight = getattr(module, 'base_layer', module).weight
        rows, columns = weight.shape
        size = weight.element_size()
        ffn_values += weight.numel()
        dense_ffn_bytes += weight.numel() * size
        words = ((rows + 1) // 2) * columns if kind in ('up_proj', 'gate_proj') else rows * ((columns + 1) // 2)
        packed_bytes += 2 * words + 4 * rows
        extra = args.stripv9_recovery_rank * (rows + columns) if kind != 'gate_proj' else 0
        recovery_values += extra
        recovery_bytes += extra * weight.element_size()

    packed_model = dict(stored_weight_values=baseline['stored_weight_values'] + recovery_values,
                        stored_weight_bytes=baseline['stored_weight_bytes'] - dense_ffn_bytes +
                        packed_bytes + recovery_bytes)

    log_record(logger, 'planned_compression', dense_model=baseline, packed_ffn_dense_attention=packed_model,
               ffn_gate_up_down=dict(weight_values=ffn_values, dense_bytes=dense_ffn_bytes, packed_bytes=packed_bytes,
                                memory_reduction_percent=round(
                                    100 * (dense_ffn_bytes - packed_bytes) / dense_ffn_bytes, 4)),
               packed_ffn_model_memory_reduction_percent=round(
                   100 * (baseline['stored_weight_bytes'] - packed_model['stored_weight_bytes']) /
                   baseline['stored_weight_bytes'], 4),
               recovery_extra_weight_values=recovery_values,
               recovery_extra_weight_bytes=recovery_bytes)


@torch.no_grad()
def calibrate_ffn(blocks, records, args, backend):
    packed, details = {}, []
    generator = torch.Generator().manual_seed(args.seed)
    clips = (1.0,) if args.stripv9_no_joint_clipping else CLIPS
    for name, block in tqdm(blocks.items(), desc='STRIPv9 Gate/Up/Down calibration'):
        up, down, gate = block.up_proj, block.down_proj, block.gate_proj
        device = gate.weight.device
        _, inputs, targets = records.pop(name)
        inputs, targets = inputs.to(device), targets.to(device)
        denominator = targets.float().square().sum().clamp_min(1e-30)
        up_delta = adapter_output(up, inputs)
        gate_outputs, up_outputs, down_candidates = {}, {}, {}
        for clip in clips:
            gate_layer = PackedLinear(gate, 0, clip)
            up_layer = PackedLinear(up.base_layer, 0, clip)
            gate_outputs[clip] = block.act_fn(gate_layer(inputs))
            up_outputs[clip] = (up_layer(inputs) + up_delta).to(inputs.dtype)
            down_candidates[clip] = PackedLinear(down.base_layer, 1, clip)
        del gate_layer, up_layer
        best = None
        for gate_clip in clips:
            for up_clip in clips:
                intermediate = gate_outputs[gate_clip] * up_outputs[up_clip]
                down_delta = adapter_output(down, intermediate)
                for down_clip in clips:
                    output = (down_candidates[down_clip](intermediate) + down_delta).to(inputs.dtype)
                    error = ((output.float() - targets.float()).square().sum() / denominator).item()
                    if not math.isfinite(error):
                        continue
                    key = (error, -gate_clip, -up_clip, -down_clip)
                    if best is None or key < best:
                        best = key
        if best is None:
            raise ValueError(f'No finite STRIPv9 calibration candidate for {name}')
        error, gate_clip, up_clip, down_clip = best[0], -best[1], -best[2], -best[3]
        replacements = {'gate_proj': PackedLinear(gate, 0, gate_clip, backend)}
        for kind, original, axis, clip in (('up_proj', up, 0, up_clip), ('down_proj', down, 1, down_clip)):
            base = PackedLinear(original.base_layer, axis, clip, backend)
            replacements[kind] = PackedLoRA(base, original, args.stripv9_recovery_rank, generator)
        for module in replacements.values():
            module.requires_grad_(False)
        packed[name] = replacements
        details.append(dict(block=name, tokens=len(inputs), gate_clip=gate_clip, up_clip=up_clip,
                            down_clip=down_clip, reconstruction_error=error))
        del gate_outputs, up_outputs, down_candidates, intermediate, down_delta, output, inputs, targets, up_delta
    return packed, details


def recover(model, blocks, originals, packed, fit, args, device, assess, generation):
    # v8's recovery operates on the same low-rank wrappers and loss callbacks.
    from argparse import Namespace
    options = vars(args).copy()
    options.update({name.replace('stripv9_', 'stripv8_', 1): value
                    for name, value in vars(args).items() if name.startswith('stripv9_')})
    return shared.recover(model, blocks, originals, packed, fit, Namespace(**options),
                          device, assess, generation)


@torch.no_grad()
def run(model, guide_loader, eval_loader, args, logger, *, search_loader, fit_loader,
        evaluator=evaluate, generation=False, accuracy_label='Evaluation accuracy'):
    model.eval().requires_grad_(False)
    device = next(model.parameters()).device
    dtype = getattr(args, 'torch_dtype', None)
    supports_triton = (device.type == 'cuda' and dtype in ('bfloat16', 'float16') and
                       torch.cuda.get_device_capability(device)[0] >= 8 and importlib.util.find_spec('triton') is not None)
    backend = args.stripv9_backend
    if backend == 'auto':
        backend = 'triton' if supports_triton else 'reference'
    if backend == 'triton' and not supports_triton:
        raise ValueError('STRIPv9 Triton backend requires Triton and CUDA capability 8+ with BF16 or FP16')
    modules = {n: m for n, m in model.named_modules() if hasattr(m, 'lora_A') and len(m.lora_A)}
    expected = {n for n, _ in model.named_modules() if n.rsplit('.', 1)[-1] in TARGETS}
    if (not modules or modules.keys() != expected or
            any(not isinstance(m.base_layer, nn.Linear) or set(m.lora_A) != {'LORA'} or
                m.lora_A['LORA'].weight.shape[0] != args.lora_rank or m.active_adapters != ['LORA'] or
                m.merged or m.disable_adapters or m.fan_in_fan_out or
                m.lora_B['LORA'].bias is not None
                for m in modules.values())):
        raise ValueError(f'STRIPv9 requires ordinary rank-{args.lora_rank} LoRA on the target linear projections')
    attention = {n: m for n, m in modules.items() if n.rsplit('.', 1)[-1] in ATTENTION}
    blocks = {name: block for name, block in model.named_modules()
              if all(hasattr(block, attr) for attr in ('up_proj', 'gate_proj', 'down_proj', 'act_fn'))}
    if not attention or not blocks or len(attention) != 4 * len(blocks) or len(modules) != 6 * len(blocks):
        raise ValueError('STRIPv9 requires paired Llama-style attention and gated FFN blocks')
    for name, block in blocks.items():
        if (modules.get(f'{name}.up_proj') is not block.up_proj or
                modules.get(f'{name}.down_proj') is not block.down_proj or
                not isinstance(block.gate_proj, nn.Linear)):
            raise ValueError('STRIPv9 requires plain Gate and LoRA-wrapped Up/Down')
    originals = {name: {kind: getattr(block, kind) for kind in FFN}
                 for name, block in blocks.items()}
    benchmark_batch = next(iter(eval_loader))
    evaluations = {}

    def assess(phase, *, official=True, **fields):
        loader = eval_loader if official else search_loader
        score, predictions = evaluator(model, loader, device)
        if official:
            measure_memory = not args.stripv9_scores_only or phase in ('bf16_baseline', 'ffn_after_recovery')
            result = dict(**score, weight_bytes=storage_bytes(model), **weight_footprint(model),
                          **(benchmark(model, benchmark_batch, device) if measure_memory else {}))
            evaluations[phase] = result
        else:
            result = score
        log_record(logger, 'evaluation', phase=phase, **fields, **result)
        return result, predictions

    log_record(logger, 'hyperparameters', packed_backend=backend, ffn_precision='shared_e4_s1m5_pair', target_count=len(modules),
               guide_samples=len(guide_loader.dataset), search_samples=len(search_loader.dataset))
    assess('bf16_baseline')
    records = collect_ffn(model, blocks, guide_loader, device, args.stripv9_calibration_tokens, args.seed)
    packed, calibration = calibrate_ffn(blocks, records, args, backend)
    for name, block in blocks.items():
        for kind, replacement in packed[name].items():
            setattr(block, kind, replacement)
            original = originals[name][kind]
            getattr(original, 'base_layer', original).to('cpu')

    assess('ffn_before_recovery')
    best_step = recover(model, blocks, originals, packed, fit_loader, args, device, assess, generation)
    result, (predictions, targets) = assess('ffn_after_recovery', selected=True, recovery_step=best_step)
    baseline = evaluations['bf16_baseline']
    resource_keys = ('stored_weight_values', 'stored_weight_bytes', 'peak_allocated_bytes')
    before = {key: baseline[key] for key in resource_keys if key in baseline}
    after = {key: result[key] for key in before}
    reduction = {key: round(100 * (before[key] - after[key]) / before[key], 4)
                 for key in before if before[key] > 0}
    log_record(logger, 'compression', before=before, after=after, reduction_percent=reduction,
               batch_size=result.get('benchmark_batch_size'),
               sequence_length=result.get('benchmark_sequence_length'))
    if args.stripv9_scores_only:
        return
    if not generation:
        predictions = [dict(id=i, prediction=str(p), predicted_label=str(p), reference=str(t), correct=p == t)
                       for i, (p, t) in enumerate(zip(predictions.argmax(-1).tolist(), targets.tolist()))]
    packed_bytes = adapter_bytes = 0
    for replacements in packed.values():
        for module in replacements.values():
            base = getattr(module, 'base_layer', module)
            packed_bytes += sum(tensor.numel() * tensor.element_size() for tensor in (base.words, base.scale))
            adapter_bytes += sum(parameter.numel() * parameter.element_size() for parameter in module.parameters())
    selected = dict(**result, recovery_step=best_step,
                    packed_backend=backend, ffn_precision='shared_e4_s1m5_pair')
    for filename, payload in (
        ('predictions.json', dict(**selected, predictions=predictions)),
        ('stripv9_metrics.json', dict(selected=selected, evaluations=evaluations,
                                     calibration=calibration, ffn_packed_bytes=packed_bytes,
                                     ffn_adapter_bytes=adapter_bytes)),
    ):
        path = Path(args.output_dir) / filename
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(payload, indent=2))
        temporary.replace(path)
