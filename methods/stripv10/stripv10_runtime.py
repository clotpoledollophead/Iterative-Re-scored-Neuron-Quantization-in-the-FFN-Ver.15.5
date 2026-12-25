"""GEPQ ver8-INT8+ (M2--M8), without attention/FFN pruning or recovery.

Train ordinary BF16 LoRA first. Offline: fold W0+sBA, calibrate Up/Down
jointly against original BF16 FFN outputs, then calibrate Gate with Up/Down
fixed. Attention clips minimize weight MSE. Token embeddings use clip 1.
No INT4 allocation, DEU, SVD, channel removal, or runtime adapter branches.
"""
import importlib.util
import json
import math
from pathlib import Path

import torch
from torch import nn
from tqdm.auto import tqdm

from core.strip_common import evaluate, log_record as structured_record, make_logger as structured_logger
from methods.stripv8.stripv8_runtime import collect_ffn, benchmark
from methods.stripv10.stripv10_packed import PackedLinear, PackedEmbedding, quantize, reference_linear

ATTENTION = ('q_proj', 'k_proj', 'v_proj', 'o_proj')
TARGETS = (*ATTENTION, 'up_proj', 'down_proj')
FFN = ('gate_proj', 'up_proj', 'down_proj')
CLIPS = (1.0, 0.995, 0.99, 0.98, 0.95)


def add_arguments(parser):
    group = parser.add_argument_group('STRIPv10 GEPQ ver8-INT8+ (no pruning)')
    group.add_argument('--stripv10_guide_samples', type=int, default=16)
    # Preserve the existing fit/guide/search separation; no official evaluation
    # data is used to select quantization clips. No recovery uses search labels.
    group.add_argument('--stripv10_search_samples', type=int, default=512)
    group.add_argument('--stripv10_calibration_tokens', type=int, default=2048)
    group.add_argument('--stripv10_backend', choices=('auto', 'reference', 'triton'), default='auto')
    group.add_argument('--stripv10_scores_only', action='store_true')


def prepare(args):
    if args.action != 'train' or args.adapter_path or args.version in {'statistics', 'gradient'} or args.time:
        raise ValueError('STRIPv10 requires a fresh training run')
    if args.torch_dtype != 'bfloat16':
        raise ValueError('STRIPv10 uses BF16 activations and BF16 LoRA training')
    if args.lora_rank not in (16, 32) or set(args.target_modules or TARGETS) != set(TARGETS):
        raise ValueError('STRIPv10 requires rank-16 or rank-32 LoRA on Q/K/V/O/Up/Down')
    if min(args.stripv10_guide_samples, args.stripv10_search_samples, args.stripv10_calibration_tokens) < 1:
        raise ValueError('STRIPv10 calibration sizes must be positive')
    args.target_modules = list(TARGETS)


def make_logger(args):
    logger = structured_logger(args, mode='stripv10')
    logger.stripv10_score_task = (getattr(args, 'task_name', None) or getattr(args, 'dataset_name', None)) if args.stripv10_scores_only else None
    return logger


def log_record(logger, event_type, **fields):
    task = getattr(logger, 'stripv10_score_task', None)
    if task is None:
        structured_record(logger, event_type, **fields)
    elif event_type in ('evaluation', 'compression'):
        if event_type == 'evaluation':
            fields = {key: fields[key] for key in ('phase', 'step', 'accuracy', 'exact_match', 'pass_at_1') if key in fields}
        structured_record(logger, event_type, **fields)
        print('STRIPV10_SCORE ' + json.dumps(dict(task=task, type=event_type, **fields)), flush=True)


def weight_footprint(model):
    seen, values, size = set(), 0, 0

    def count(tensor, logical=None):
        nonlocal values, size
        if tensor is not None and id(tensor) not in seen:
            seen.add(id(tensor))
            values += tensor.numel() if logical is None else logical
            size += tensor.numel() * tensor.element_size()

    for tensor in model.parameters():
        count(tensor)
    for module in model.modules():
        if isinstance(module, (PackedLinear, PackedEmbedding)):
            logical = (module.out_features * module.in_features if isinstance(module, PackedLinear)
                       else module.num_embeddings * module.embedding_dim)
            count(module.words, logical)
            count(module.scale, 0)
            count(getattr(module, 'bias', None))
    return dict(stored_weight_values=values, stored_weight_bytes=size)


@torch.no_grad()
def folded_weight(module):
    if not hasattr(module, 'lora_A'):
        return module.weight.float()
    return (module.base_layer.weight.float() + module.scaling['LORA'] *
            (module.lora_B['LORA'].weight.float() @ module.lora_A['LORA'].weight.float()))


def bias_of(module):
    return getattr(module, 'base_layer', module).bias


def error(output, target):
    return ((output.float() - target.float()).square().sum() /
            target.float().square().sum().clamp_min(1e-30)).item()


@torch.no_grad()
def calibrate_block(block, inputs, targets, backend):
    """M3/M6 followed by M4/M7, using the source's coordinate search order.

    Fold in FP32 before quantizing Up/Down. Unlike retaining separate adapter
    branches this introduces one folded-weight rounding, then INT8 error.
    Targets are actual BF16 FFN outputs, including the original LoRA branches.
    """
    up, down, gate = block.up_proj, block.down_proj, block.gate_proj
    wu, wd = folded_weight(up), folded_weight(down)
    gate_output = block.act_fn(gate(inputs))
    down_candidates = {c: quantize(wd, c) for c in CLIPS}
    best = None
    for cu in CLIPS:
        qu, su = quantize(wu, cu)
        hidden = gate_output * reference_linear(inputs, qu, su, bias_of(up))
        for cd, (qd, sd) in down_candidates.items():
            key = (error(reference_linear(hidden, qd, sd, bias_of(down)), targets), -cu, -cd)
            if math.isfinite(key[0]) and (best is None or key < best):
                best = key
    if best is None:
        raise ValueError('No finite folded Up/Down calibration candidate')
    folded_error, cu, cd = best[0], -best[1], -best[2]
    qu, su = quantize(wu, cu)
    qd, sd = down_candidates[cd]
    block.up_proj = PackedLinear(qu, su, 0, bias_of(up), backend)
    block.down_proj = PackedLinear(qd, sd, 1, bias_of(down), backend)
    # Release FP32 merged matrices and grid candidates before Gate calibration.
    del wu, wd, down_candidates, qu, su, qd, sd, hidden, gate_output
    up.to('cpu')
    down.to('cpu')
    fixed_up = block.up_proj(inputs)
    best = None
    for cg in CLIPS:
        qg, sg = quantize(gate.weight, cg)
        output = block.down_proj(block.act_fn(reference_linear(inputs, qg, sg, gate.bias)) * fixed_up)
        key = (error(output, targets), -cg)
        if math.isfinite(key[0]) and (best is None or key < best):
            best = key
    if best is None:
        raise ValueError('No finite Gate calibration candidate')
    cg = -best[1]
    qg, sg = quantize(gate.weight, cg)
    block.gate_proj = PackedLinear(qg, sg, 0, gate.bias, backend)
    gate.to('cpu')
    return dict(tokens=len(inputs), up_clip=cu, down_clip=cd, gate_clip=cg,
                folded_error=folded_error, gate_error=best[0])


@torch.no_grad()
def pack_attention(module, backend):
    # GEPQ first folds dense attention to the original BF16 dtype, then searches
    # weight MSE on that rounded matrix. Up/Down above intentionally differ.
    weight = folded_weight(module).to(module.base_layer.weight.dtype)
    best = None
    for clip in CLIPS:
        q, scale = quantize(weight, clip)
        key = ((q.float() * scale[:, None] - weight.float()).square().sum().item(), -clip)
        if math.isfinite(key[0]) and (best is None or key < best):
            best = key
    if best is None:
        raise ValueError('No finite attention clipping candidate')
    clip = -best[1]
    q, scale = quantize(weight, clip)
    return PackedLinear(q, scale, 0, bias_of(module), backend), clip


def replace(model, name, replacement):
    parent, _, child = name.rpartition('.')
    setattr(model.get_submodule(parent), child, replacement)


@torch.no_grad()
def run(model, guide_loader, eval_loader, args, logger, *, search_loader, fit_loader=None,
        evaluator=evaluate, generation=False, accuracy_label='Evaluation accuracy'):
    model.eval().requires_grad_(False)
    device = next(model.parameters()).device
    supports_triton = (device.type == 'cuda' and torch.cuda.get_device_capability(device)[0] >= 8
                       and importlib.util.find_spec('triton') is not None)
    backend = args.stripv10_backend
    if backend == 'auto':
        backend = 'triton' if supports_triton else 'reference'
    if backend == 'triton' and not supports_triton:
        raise ValueError('STRIPv10 Triton requires CUDA capability 8+ and Triton')
    modules = {n: m for n, m in model.named_modules() if hasattr(m, 'lora_A') and len(m.lora_A)}
    expected = {n for n, _ in model.named_modules() if n.rsplit('.', 1)[-1] in TARGETS}
    if (not modules or modules.keys() != expected or
            any(not isinstance(m.base_layer, nn.Linear) or set(m.lora_A) != {'LORA'} or
                m.lora_A['LORA'].weight.shape[0] != args.lora_rank or m.active_adapters != ['LORA'] or
                m.merged or m.disable_adapters or m.fan_in_fan_out or m.lora_B['LORA'].bias is not None
                for m in modules.values())):
        raise ValueError('STRIPv10 requires ordinary, unmerged Q/K/V/O/Up/Down LoRA')
    attention = [n for n in modules if n.rsplit('.', 1)[-1] in ATTENTION]
    blocks = {n: m for n, m in model.named_modules()
              if all(hasattr(m, kind) for kind in (*FFN, 'act_fn'))}
    if not blocks or len(attention) != 4 * len(blocks) or len(modules) != 6 * len(blocks):
        raise ValueError('STRIPv10 requires Llama-style attention and gated FFN blocks')
    for name, block in blocks.items():
        if (modules.get(f'{name}.up_proj') is not block.up_proj or
                modules.get(f'{name}.down_proj') is not block.down_proj or not isinstance(block.gate_proj, nn.Linear)):
            raise ValueError('STRIPv10 requires plain Gate and LoRA Up/Down')
    del modules
    embedding = model.get_input_embeddings()
    if not isinstance(embedding, nn.Embedding) or embedding.max_norm is not None:
        raise ValueError('STRIPv10 requires a plain token embedding without max_norm')
    head = model.get_output_embeddings()
    tied = head is not None and getattr(head, 'weight', None) is embedding.weight
    if tied and (not isinstance(head, nn.Linear) or head.bias is not None):
        raise ValueError('STRIPv10 requires a bias-free linear tied output head')
    # Do not keep GPU references to replaced layers through local variables.
    del head, embedding
    batch = next(iter(eval_loader))
    evaluations = {}

    def assess(phase):
        score, predictions = evaluator(model, eval_loader, device)
        result = dict(**score, **weight_footprint(model), **benchmark(model, batch, device))
        evaluations[phase] = result
        log_record(logger, 'evaluation', phase=phase, **result)
        return result, predictions

    log_record(logger, 'hyperparameters', method='GEPQ/ver8-INT8plus/no-pruning',
               packed_backend=backend, weight_precision='symmetric_int8_pair', activation_precision='bfloat16',
               attention_pruning=False, ffn_pruning=False, recovery_steps=0,
               guide_samples=len(guide_loader.dataset), search_samples=len(search_loader.dataset))
    baseline, _ = assess('bf16_baseline')
    records = collect_ffn(model, blocks, guide_loader, device, args.stripv10_calibration_tokens, args.seed)
    calibration = []
    for name, block in tqdm(blocks.items(), desc='STRIPv10 folded FFN calibration', disable=args.stripv10_scores_only):
        _, inputs, targets = records.pop(name)
        detail = calibrate_block(block, inputs.to(device), targets.to(device), backend)
        calibration.append(dict(block=name, **detail))
    del inputs, targets, records
    attention_clips = []
    for name in attention:
        module = model.get_submodule(name)
        packed, clip = pack_attention(module, backend)
        replace(model, name, packed)
        module.to('cpu')
        attention_clips.append(dict(layer=name, clip=clip))
    del module, packed
    embedding = model.get_input_embeddings()
    packed_embedding = PackedEmbedding(embedding)
    model.set_input_embeddings(packed_embedding)
    if tied:
        model.set_output_embeddings(packed_embedding.tied_linear(backend))
    embedding.to('cpu')
    del embedding
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    result, (predictions, targets) = assess('int8plus_final')
    keys = ('stored_weight_values', 'stored_weight_bytes', 'peak_allocated_bytes')
    before = {k: baseline[k] for k in keys if k in baseline}
    after = {k: result[k] for k in before}
    log_record(logger, 'compression', before=before, after=after,
               reduction_percent={k: round(100 * (before[k] - after[k]) / before[k], 4) for k in before if before[k]})
    if not generation and not args.stripv10_scores_only:
        predictions = [dict(id=i, prediction=str(p), reference=str(t), correct=p == t)
                       for i, (p, t) in enumerate(zip(predictions.argmax(-1).tolist(), targets.tolist()))]
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics = dict(selected=result, evaluations=evaluations, calibration=calibration,
                   attention_clips=attention_clips, packed_backend=backend, weight_precision='symmetric_int8_pair',
                   activation_precision='bfloat16', attention_pruning=False, ffn_pruning=False, recovery_steps=0,
                   tied_embeddings=tied, packing='two_signed_int8_per_int16_with_fp32_row_scales', source='GEPQ/ver8_INT8plus.md section 7.5 (M2--M8)')
    artifacts = [('stripv10_metrics.json', metrics)]
    if not args.stripv10_scores_only:
        artifacts.append(('predictions.json', dict(**result, predictions=predictions)))
    for filename, payload in artifacts:
        path = output / filename
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(payload, indent=2))
        temporary.replace(path)
