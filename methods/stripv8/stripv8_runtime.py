"""STRIPv8 packed FP8 FFN calibration and LoRA recovery."""
import importlib.util
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from tqdm.auto import tqdm

from core.strip_common import FactorizedLinear, evaluate, log_record as structured_record
from core.strip_common import make_logger as structured_logger
from methods.stripv8.stripv8_packed import PackedLinear, PackedLoRA, quantize, reference_linear

ATTENTION = ('q_proj', 'k_proj', 'v_proj', 'o_proj')
TARGETS = (*ATTENTION, 'up_proj', 'down_proj')
CLIPS = (1.0, 0.995, 0.99, 0.98, 0.95)


def add_arguments(parser):
    group = parser.add_argument_group('STRIPv8 packed FFN')
    group.add_argument('--stripv8_guide_samples', type=int, default=16)
    group.add_argument('--stripv8_search_samples', type=int, default=512)
    group.add_argument('--stripv8_calibration_tokens', type=int, default=2048)
    group.add_argument('--stripv8_backend', choices=('auto', 'reference', 'triton'), default='auto')
    group.add_argument('--stripv8_recovery_steps', type=int, default=100)
    group.add_argument('--stripv8_recovery_rank', type=int, default=0)
    group.add_argument('--stripv8_recovery_lr', type=float, default=2e-5)
    group.add_argument('--stripv8_reconstruction_weight', type=float, default=0.0)
    group.add_argument('--stripv8_no_joint_clipping', action='store_true')
    group.add_argument('--stripv8_scores_only', action='store_true')


def prepare(args):
    if args.action != 'train' or args.adapter_path or args.version in {'statistics', 'gradient'} or args.time:
        raise ValueError('STRIPv8 requires a fresh training run')
    if args.lora_rank not in (16, 32) or set(args.target_modules or TARGETS) != set(TARGETS):
        raise ValueError('STRIPv8 requires rank-16 or rank-32 LoRA on Q/K/V/O/Up/Down')
    if min(args.stripv8_guide_samples, args.stripv8_search_samples, args.stripv8_calibration_tokens) < 1:
        raise ValueError('STRIPv8 guide, search, and calibration sizes must be positive')
    if (min(args.stripv8_recovery_steps, args.stripv8_recovery_rank, args.stripv8_reconstruction_weight) < 0
            or not args.stripv8_recovery_lr > 0):
        raise ValueError('Invalid STRIPv8 recovery configuration')
    args.target_modules = list(TARGETS)


def make_logger(args):
    logger = structured_logger(args, mode='stripv8')
    logger.stripv8_score_task = args.task_name if args.stripv8_scores_only else None
    return logger


def log_record(logger, event_type, **fields):
    task = getattr(logger, 'stripv8_score_task', None)
    if task is None:
        structured_record(logger, event_type, **fields)
    elif event_type in ('evaluation', 'compression', 'planned_compression'):
        record = fields
        if event_type == 'evaluation':
            record = {key: fields[key] for key in ('phase', 'step', 'accuracy')
                      if key in fields}
        structured_record(logger, event_type, **record)
        print('STRIPV8_SCORE ' + json.dumps(dict(task=task, type=event_type, **record)), flush=True)


def storage_bytes(model):
    return sum(t.numel() * t.element_size() for t in (*model.parameters(), *model.buffers()))


def weight_footprint(model):
    parameters = list(model.parameters())
    seen = {id(tensor) for tensor in parameters}
    values = sum(tensor.numel() for tensor in parameters)
    weight_bytes = sum(tensor.numel() * tensor.element_size() for tensor in parameters)

    def count_buffer(tensor, *, logical_count=None):
        nonlocal values, weight_bytes
        if tensor is not None and id(tensor) not in seen:
            seen.add(id(tensor))
            values += tensor.numel() if logical_count is None else logical_count
            weight_bytes += tensor.numel() * tensor.element_size()

    for layer in model.modules():
        if isinstance(layer, FactorizedLinear):
            count_buffer(layer.left)
            count_buffer(layer.right)
            count_buffer(layer.bias)
        elif isinstance(layer, PackedLinear):
            count_buffer(layer.words, logical_count=layer.in_features * layer.out_features)
            count_buffer(layer.scale, logical_count=0)
            count_buffer(layer.bias)
    return dict(stored_weight_values=values, stored_weight_bytes=weight_bytes)


def log_planned_compression(model, args, logger):
    """Count deployed weights and bytes using shapes, before any optimizer step."""
    baseline = weight_footprint(model)
    packed_bytes = dense_ffn_bytes = ffn_values = recovery_values = recovery_bytes = 0
    for name, module in model.named_modules():
        kind = name.rsplit('.', 1)[-1]
        if kind not in ('up_proj', 'down_proj') or not hasattr(module, 'lora_A'):
            continue
        weight = module.base_layer.weight
        rows, columns = weight.shape
        size = weight.element_size()
        ffn_values += weight.numel()
        dense_ffn_bytes += weight.numel() * size
        words = ((rows + 1) // 2) * columns if kind == 'up_proj' else rows * ((columns + 1) // 2)
        packed_bytes += 2 * words + 4 * rows
        extra = args.stripv8_recovery_rank * (rows + columns)
        recovery_values += extra
        recovery_bytes += extra * module.lora_A['LORA'].weight.element_size()

    packed_model = dict(stored_weight_values=baseline['stored_weight_values'] + recovery_values,
                        stored_weight_bytes=baseline['stored_weight_bytes'] - dense_ffn_bytes +
                        packed_bytes + recovery_bytes)

    log_record(logger, 'planned_compression', dense_model=baseline, packed_ffn_dense_attention=packed_model,
               ffn_up_down=dict(weight_values=ffn_values, dense_bytes=dense_ffn_bytes, packed_bytes=packed_bytes,
                                memory_reduction_percent=round(
                                    100 * (dense_ffn_bytes - packed_bytes) / dense_ffn_bytes, 4)),
               packed_ffn_model_memory_reduction_percent=round(
                   100 * (baseline['stored_weight_bytes'] - packed_model['stored_weight_bytes']) /
                   baseline['stored_weight_bytes'], 4),
               recovery_extra_weight_values=recovery_values,
               recovery_extra_weight_bytes=recovery_bytes)


@torch.no_grad()
def collect_ffn(model, blocks, loader, device, limit, seed):
    records, handles = {}, []
    generator = torch.Generator().manual_seed(seed)
    mask, keys = None, None
    for name, block in blocks.items():
        def capture(_, inputs, outputs, name=name):
            x = inputs[0][mask].detach().cpu()
            y = outputs[mask].detach().cpu()
            priorities = keys
            if name in records:
                old_keys, old_x, old_y = records[name]
                priorities, x, y = (torch.cat(pair) for pair in ((old_keys, keys), (old_x, x), (old_y, y)))
            index = priorities.topk(min(limit, len(priorities))).indices
            records[name] = priorities[index], x[index], y[index]
        handles.append(block.register_forward_hook(capture))
    try:
        for batch in loader:
            inputs = {key: value.to(device) for key, value in batch.items() if torch.is_tensor(value)}
            mask = inputs['attention_mask'].bool()
            keys = torch.rand(int(mask.sum()), generator=generator)
            model(**inputs, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    if set(records) != set(blocks) or any(not len(row[0]) for row in records.values()):
        raise ValueError('FFN guide did not capture non-padding activations for every block')
    return records


def adapter_output(module, x):
    a, b = module.lora_A['LORA'], module.lora_B['LORA']
    return b(a(x.to(a.weight.dtype))) * module.scaling['LORA']


@torch.no_grad()
def calibrate_ffn(blocks, records, args, backend):
    packed, details = {}, []
    generator = torch.Generator().manual_seed(args.seed)
    clips = (1.0,) if args.stripv8_no_joint_clipping else CLIPS
    for name, block in tqdm(blocks.items(), desc='STRIPv8 FFN joint calibration'):
        up, down = block.up_proj, block.down_proj
        up_base, down_base = up.base_layer, down.base_layer
        device = up_base.weight.device
        _, inputs, targets = records.pop(name)
        inputs, targets = inputs.to(device), targets.to(device)
        best = None
        gate = block.act_fn(block.gate_proj(inputs))
        up_delta = adapter_output(up, inputs)
        denominator = targets.float().square().sum().clamp_min(1e-30)
        for up_clip in clips:
            qu, su = quantize(up_base.weight, up_clip)
            intermediate = gate * (reference_linear(inputs, qu, su, up_base.bias, 0) + up_delta).to(inputs.dtype)
            down_delta = adapter_output(down, intermediate)
            for down_clip in clips:
                qd, sd = quantize(down_base.weight, down_clip)
                output = (reference_linear(intermediate, qd, sd, down_base.bias, 1) + down_delta).to(inputs.dtype)
                error = ((output.float() - targets.float()).square().sum() / denominator).item()
                key = (error, -up_clip, -down_clip)
                if best is None or key < best:
                    best = key
        error, up_clip, down_clip = best[0], -best[1], -best[2]
        pair = {}
        for kind, original, axis, clip in (('up_proj', up, 0, up_clip), ('down_proj', down, 1, down_clip)):
            original_base = original.base_layer
            values, scale = quantize(original_base.weight, clip)
            base = PackedLinear(values, scale, axis, original_base.bias, backend)
            pair[kind] = PackedLoRA(base, original, args.stripv8_recovery_rank, generator)
        for module in pair.values():
            module.requires_grad_(False)
        packed[name] = pair
        details.append(dict(block=name, tokens=len(inputs), up_clip=up_clip, down_clip=down_clip,
                            reconstruction_error=error))
    return packed, details


def recover(model, blocks, originals, packed, fit, args, device, assess, generation):
    with torch.no_grad():
        baseline, _ = assess('recovery_search', official=False, step=0)
    best_accuracy = baseline['accuracy']
    best_step = 0
    if not args.stripv8_recovery_steps:
        return best_step
    parameters = [p for pair in packed.values() for module in pair.values()
                  for p in module.recovery_parameters()]
    for parameter in parameters:
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(parameters, lr=args.stripv8_recovery_lr, weight_decay=0)
    best = [p.detach().cpu().clone() for p in parameters]
    handles, losses = [], []
    attention_mask = None
    if args.stripv8_reconstruction_weight:
        for name, block in blocks.items():
            up, down = originals[name]['up_proj'], originals[name]['down_proj']
            up.base_layer.to(device)
            down.base_layer.to(device)
            gate = originals[name].get('gate_proj', block.gate_proj)
            gate.to(device)
            with torch.no_grad():
                snapshots = [(m.lora_A['LORA'].weight.detach().clone(),
                              m.lora_B['LORA'].weight.detach().clone(), m.scaling['LORA'])
                             for m in (up, down)]

            def reconstruction(_, inputs, output, block=block, up=up, down=down, snapshots=snapshots, gate=gate):
                if not torch.is_grad_enabled():
                    return
                x = inputs[0][attention_mask]
                student = output[attention_mask]
                with torch.no_grad():
                    def teacher_linear(layer, snapshot, values):
                        a, b, scaling = snapshot
                        return layer.base_layer(values) + F.linear(F.linear(values.to(a.dtype), a), b) * scaling

                    intermediate = block.act_fn(gate(x)) * teacher_linear(up, snapshots[0], x)
                    teacher = teacher_linear(down, snapshots[1], intermediate).float()
                losses.append((student.float() - teacher).square().sum() /
                              teacher.square().sum().clamp_min(1e-30))

            handles.append(block.register_forward_hook(reconstruction))
    accumulation = args.gradient_accumulation_steps
    batches = iter(fit)
    try:
        # Evaluation mode keeps the fixed backbone deterministic and allows autograd.
        for step in tqdm(range(1, args.stripv8_recovery_steps + 1), desc=f"{getattr(args, 'mode', 'stripv8').upper()} recovery"):
            optimizer.zero_grad(set_to_none=True)
            for _ in range(accumulation):
                batch = next(batches, None)
                if batch is None:
                    batches = iter(fit)
                    batch = next(batches)
                inputs = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
                attention_mask = inputs['attention_mask'].bool()
                losses.clear()
                with torch.enable_grad():
                    loss = model(**inputs, use_cache=False).loss
                    if losses:
                        loss = loss + args.stripv8_reconstruction_weight * torch.stack(losses).mean()
                    (loss / accumulation).backward()
                losses.clear()
                del loss
            optimizer.step()
            if step % 25 == 0 or step == args.stripv8_recovery_steps:
                with torch.no_grad():
                    score, _ = assess('recovery_search', official=False, step=step)
                if score['accuracy'] > best_accuracy:
                    best_accuracy, best_step = score['accuracy'], step
                    best = [p.detach().cpu().clone() for p in parameters]
        with torch.no_grad():
            for parameter, value in zip(parameters, best):
                parameter.copy_(value)
    finally:
        for handle in handles:
            handle.remove()
        for pair in originals.values():
            for original in pair.values():
                getattr(original, 'base_layer', original).to('cpu')
        for parameter in parameters:
            parameter.requires_grad_(False)
            parameter.grad = None
    return best_step


@torch.no_grad()
def benchmark(model, batch, device):
    if device.type != 'cuda':
        return {}
    inputs = {key: batch[key].to(device) for key in ('input_ids', 'attention_mask')}
    torch.cuda.empty_cache()
    for _ in range(3):
        model(**inputs, use_cache=False)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(15):
        start = time.perf_counter()
        model(**inputs, use_cache=False)
        torch.cuda.synchronize(device)
        times.append((time.perf_counter() - start) * 1000)
    times.sort()
    return dict(forward_median_ms=times[len(times) // 2], forward_p95_ms=times[math.ceil(0.95 * len(times)) - 1],
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                benchmark_batch_size=inputs['input_ids'].size(0), benchmark_sequence_length=inputs['input_ids'].size(1))


@torch.no_grad()
def run(model, guide_loader, eval_loader, args, logger, *, search_loader, fit_loader,
        evaluator=evaluate, generation=False, accuracy_label='Evaluation accuracy'):
    model.eval().requires_grad_(False)
    device = next(model.parameters()).device
    dtype = getattr(args, 'torch_dtype', None)
    supports_triton = (device.type == 'cuda' and dtype in ('bfloat16', 'float16') and
                       torch.cuda.get_device_capability(device)[0] >= 8 and importlib.util.find_spec('triton') is not None)
    backend = args.stripv8_backend
    if backend == 'auto':
        backend = 'triton' if supports_triton else 'reference'
    if backend == 'triton' and not supports_triton:
        raise ValueError('STRIPv8 Triton backend requires Triton and CUDA capability 8+ with BF16 or FP16')
    modules = {n: m for n, m in model.named_modules() if hasattr(m, 'lora_A') and len(m.lora_A)}
    expected = {n for n, _ in model.named_modules() if n.rsplit('.', 1)[-1] in TARGETS}
    if (not modules or modules.keys() != expected or
            any(not isinstance(m.base_layer, nn.Linear) or set(m.lora_A) != {'LORA'} or
                m.lora_A['LORA'].weight.shape[0] != args.lora_rank or m.active_adapters != ['LORA'] or
                m.merged or m.disable_adapters or m.fan_in_fan_out or
                m.lora_B['LORA'].bias is not None
                for m in modules.values())):
        raise ValueError(f'STRIPv8 requires ordinary rank-{args.lora_rank} LoRA on the target linear projections')
    attention = {n: m for n, m in modules.items() if n.rsplit('.', 1)[-1] in ATTENTION}
    blocks = {name: block for name, block in model.named_modules()
              if all(hasattr(block, attr) for attr in ('up_proj', 'gate_proj', 'down_proj', 'act_fn'))}
    if not attention or not blocks or len(attention) != 4 * len(blocks) or len(modules) != 6 * len(blocks):
        raise ValueError('STRIPv8 requires paired Llama-style attention and gated FFN blocks')
    for name, block in blocks.items():
        if (modules.get(f'{name}.up_proj') is not block.up_proj or
                modules.get(f'{name}.down_proj') is not block.down_proj or
                not isinstance(block.gate_proj, nn.Linear)):
            raise ValueError('STRIPv8 requires plain Gate and LoRA-wrapped Up/Down')
    originals = {name: {kind: getattr(block, kind) for kind in ('up_proj', 'down_proj')}
                 for name, block in blocks.items()}
    benchmark_batch = next(iter(eval_loader))
    evaluations = {}

    def assess(phase, *, official=True, **fields):
        loader = eval_loader if official else search_loader
        score, predictions = evaluator(model, loader, device)
        if official:
            measure_memory = not args.stripv8_scores_only or phase in ('bf16_baseline', 'ffn_after_recovery')
            result = dict(**score, weight_bytes=storage_bytes(model), **weight_footprint(model),
                          **(benchmark(model, benchmark_batch, device) if measure_memory else {}))
            evaluations[phase] = result
        else:
            result = score
        log_record(logger, 'evaluation', phase=phase, **fields, **result)
        return result, predictions

    log_record(logger, 'hyperparameters', packed_backend=backend, ffn_precision='fp8_e4m3fn', target_count=len(modules),
               guide_samples=len(guide_loader.dataset), search_samples=len(search_loader.dataset))
    assess('bf16_baseline')
    records = collect_ffn(model, blocks, guide_loader, device, args.stripv8_calibration_tokens, args.seed)
    packed, calibration = calibrate_ffn(blocks, records, args, backend)
    for name, block in blocks.items():
        for kind, replacement in packed[name].items():
            setattr(block, kind, replacement)
            originals[name][kind].base_layer.to('cpu')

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
    if args.stripv8_scores_only:
        return
    if not generation:
        predictions = [dict(id=i, prediction=str(p), predicted_label=str(p), reference=str(t), correct=p == t)
                       for i, (p, t) in enumerate(zip(predictions.argmax(-1).tolist(), targets.tolist()))]
    packed_bytes = sum(b.numel() * b.element_size() for pair in packed.values()
                       for module in pair.values() for b in (module.base_layer.words, module.base_layer.scale))
    adapter_bytes = sum(p.numel() * p.element_size() for pair in packed.values()
                        for module in pair.values() for p in module.parameters())
    selected = dict(**result, recovery_step=best_step,
                    packed_backend=backend, ffn_precision='fp8_e4m3fn')
    for filename, payload in (
        ('predictions.json', dict(**selected, predictions=predictions)),
        ('stripv8_metrics.json', dict(selected=selected, evaluations=evaluations,
                                     calibration=calibration, ffn_packed_bytes=packed_bytes,
                                     ffn_adapter_bytes=adapter_bytes)),
    ):
        path = Path(args.output_dir) / filename
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(payload, indent=2))
        temporary.replace(path)
