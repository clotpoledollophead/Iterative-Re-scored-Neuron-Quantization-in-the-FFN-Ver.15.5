"""Progressive MLP-only INT2 channel allocation with original-teacher KL selection."""
from dataclasses import dataclass, asdict
import math
import time

import torch
from torch import nn
from torch.nn import functional as F

from core.lowbit import PackedLowBitLinear
from methods.stripv11.stripv11_layers import FixedLinear, tensor_bytes
from methods.stripv14.calibration import capture, probe_error, split_probes
from methods.stripv14.hybrid_policy import (mlp_damage, semantic_reference,
                                             semantic_damage, action_key)
from methods.stripv14.runtime import sections


ALGORITHM = 'mlp_channel_int2_teacher_kl_v1'


@dataclass
class Settings:
    savings: float
    tolerance: float = .005
    group_size: int = 64
    max_positions: int = 128
    probe_examples: int = 64
    mlp_max_output_error: float = .05

    def validate(self):
        if not 0 <= self.savings < 1 or not 0 <= self.tolerance < 1:
            raise ValueError('Invalid whole-model saving or tolerance')
        if self.group_size < 8 or self.group_size % 4:
            raise ValueError('INT2 group size must be divisible by four')
        if min(self.max_positions, self.probe_examples) < 1 or self.mlp_max_output_error <= 0:
            raise ValueError('Invalid calibration or quality settings')


class MixedMLP(nn.Module):
    """All original channels, with matched Gate/Up rows and Down columns in INT2."""
    def __init__(self, source, indices, group_size=64, bits=2):
        super().__init__()
        if bits not in (1,2):raise ValueError('Expected 1-bit or 2-bit MLP weights')
        self.bits=bits
        m = source.up_proj.out_features
        ids = sorted(map(int, indices))
        if len(ids) != len(set(ids)) or any(i < 0 or i >= m for i in ids):
            raise ValueError('Invalid INT2 channel membership')
        if any(getattr(source, name).bias is not None for name in ('gate_proj','up_proj','down_proj')):
            raise ValueError('V15 requires bias-free Qwen3 MLP projections')
        high = [i for i in range(m) if i not in set(ids)]
        device = source.up_proj.weight.device
        low_idx = torch.tensor(ids, device=device, dtype=torch.long)
        high_idx = torch.tensor(high, device=device, dtype=torch.long)
        self.intermediate_size = m
        self.int2_count = len(ids)
        self.group_size = group_size
        self.act_fn = source.act_fn
        # Legacy attribute names are retained for existing 2-bit checkpoint keys.
        self.int2_gate = PackedLowBitLinear(source.gate_proj.weight[low_idx], bits, group_size) if ids else None
        self.int2_up = PackedLowBitLinear(source.up_proj.weight[low_idx], bits, group_size) if ids else None
        self.int2_down = PackedLowBitLinear(source.down_proj.weight[:,low_idx], bits, group_size) if ids else None
        self.bf16_gate = FixedLinear(source.gate_proj.weight[high_idx]) if high else None
        self.bf16_up = FixedLinear(source.up_proj.weight[high_idx]) if high else None
        self.bf16_down = FixedLinear(source.down_proj.weight[:,high_idx]) if high else None
        self.requires_grad_(False)

    def forward(self, x):
        out = None
        if self.bf16_gate is not None:
            z = self.act_fn(self.bf16_gate(x)) * self.bf16_up(x)
            out = self.bf16_down(z)
        if self.int2_gate is not None:
            z = self.act_fn(self.int2_gate(x)) * self.int2_up(x)
            low = self.int2_down(z)
            out = low if out is None else out + low
        return out


def savings_table(source, group_size=64, bits=2):
    """Exact registered-tensor saving for every channel count, including Down padding."""
    h = source.up_proj.in_features
    m = source.up_proj.out_features
    if any(getattr(source, name).bias is not None for name in ('gate_proj','up_proj','down_proj')):
        raise ValueError('V15 requires bias-free Qwen3 MLP projections')
    original = tensor_bytes(source)
    if bits not in (1,2):raise ValueError('Expected 1-bit or 2-bit storage table')
    group_bytes = group_size * bits // 8 + 4
    gate_up_per_channel = 2 * math.ceil(h / group_size) * group_bytes
    return [0] + [original - (3 * h * (m-k) * 2 + k * gate_up_per_channel
                              + h * math.ceil(k / group_size) * group_bytes)
                  for k in range(1, m+1)]


@torch.no_grad()
def quantization_order(source, record, group_size=64):
    """Smallest measured INT2 channel contribution-output perturbation first."""
    device = source.up_proj.weight.device
    dtype = source.up_proj.weight.dtype
    x = record['mlp_x'].to(device=device, dtype=dtype)
    weights = record['weights'].to(device)
    qg = PackedLowBitLinear(source.gate_proj.weight, 2, group_size).weight(dtype)
    qu = PackedLowBitLinear(source.up_proj.weight, 2, group_size).weight(dtype)
    qd = PackedLowBitLinear(source.down_proj.weight, 2, group_size).weight(dtype).float()
    z = (source.act_fn(source.gate_proj(x)) * source.up_proj(x)).float()
    zq = (source.act_fn(F.linear(x,qg)) * F.linear(x,qu)).float()
    d = source.down_proj.weight.float()
    error = ((z.square() * weights[:,None]).sum(0) * d.square().sum(0)
             + (zq.square() * weights[:,None]).sum(0) * qd.square().sum(0)
             - 2 * (z*zq*weights[:,None]).sum(0) * (d*qd).sum(0)).clamp_min(0)
    return torch.argsort(error, stable=True).cpu(), error.cpu()


def candidate_counts(table, desired, minimum, remaining, tolerance_bytes):
    feasible = [k for k,s in enumerate(table) if s >= minimum and s <= remaining+tolerance_bytes]
    if not feasible:
        raise ValueError('No INT2 channel count meets the remaining byte bounds')
    center = min(feasible, key=lambda k:(abs(table[k]-desired), k))
    others = sorted(feasible, key=lambda k:(abs(k-center), abs(table[k]-desired), k))
    chosen = others[:3]
    if 0 in feasible and 0 not in chosen:
        chosen[-1] = 0
    return sorted(set(chosen))


@torch.no_grad()
def compress(model, guide, settings, *, tokenizer=None, progress=None):
    settings.validate()
    if model.config.model_type != 'qwen3':
        raise ValueError('V15 currently supports Qwen3 gated MLPs')
    if any(p.is_floating_point() and p.dtype != torch.bfloat16 for p in model.parameters()):
        raise ValueError('Load a fresh BF16 checkpoint')
    if not len(guide):
        raise ValueError('Calibration guide is empty')
    if any(isinstance(l.mlp, MixedMLP) for l in model.model.layers):
        raise ValueError('Use a fresh checkpoint for every target')
    start = time.perf_counter()
    before = sections(model)
    target = math.floor((1-settings.savings)*before['total_bytes'])
    required = before['total_bytes'] - target
    tolerance_bytes = math.floor(settings.tolerance*before['total_bytes'])
    layers = model.model.layers
    tables = [savings_table(layer.mlp,settings.group_size) for layer in layers]
    capacities = [max(t) for t in tables]
    if required > sum(capacities):
        raise ValueError('Whole-model target infeasible with MLP-only INT2')
    if getattr(guide,'gisp_all_options',False):
        guide.reset_cache()
    def emit(event,**fields):
        if progress:progress(dict(event=event,algorithm=ALGORITHM,**fields))
    emit('capture_allocation_guide',options=len(guide))
    initial = capture(model,guide,tokenizer,max_positions=settings.max_positions,
                      probes=settings.probe_examples)
    sensitivities=[]
    for i,layer in enumerate(layers):
        _,error = quantization_order(layer.mlp,initial[i],settings.group_size)
        n = max(1,len(error)//3)
        block_energy = sum(float(p['target'].float().square().mean())
                           for p in initial[i]['probes']) / max(1,len(initial[i]['probes']))
        sensitivities.append(float(error.sort().values[:n].sum()) /
                             (block_energy*layer.mlp.down_proj.out_features+1e-30))
    last_selection,_ = split_probes(initial[len(layers)-1])
    teacher = semantic_reference(model,len(layers)-1,last_selection)
    median = sorted(sensitivities)[len(sensitivities)//2]
    weights = [tensor_bytes(l.mlp)*max(.5,min(2.,math.sqrt(median/max(v,1e-12))))
               for l,v in zip(layers,sensitivities)]
    del initial
    rows=[];memberships=[]
    for i,layer in enumerate(layers):
        emit('capture_layer',layer=i)
        record = capture(model,guide,tokenizer,indices=[i],
                         max_positions=settings.max_positions,probes=settings.probe_examples)[i]
        selection,probe_split = split_probes(record)
        pilot = dict(record,probes=record['probes'][:min(2,len(record['probes']))])
        source = layer.mlp
        remaining = max(0,tensor_bytes(model)-target)
        future = sum(capacities[i+1:])
        minimum_future = max(0,remaining-future)
        desired = max(minimum_future,min(capacities[i],math.ceil(remaining*weights[i]/sum(weights[i:]))))
        local_slack = max(1,tolerance_bytes//len(layers))
        minimum = max(minimum_future,desired-local_slack)
        table = tables[i]
        counts = candidate_counts(table,desired,minimum,remaining,tolerance_bytes)
        order,error = quantization_order(source,record,settings.group_size)
        pilot_rows=[]
        for count in counts:
            chosen = order[:count].tolist()
            candidate = MixedMLP(source,chosen,settings.group_size) if count else source
            if tensor_bytes(source)-tensor_bytes(candidate) != table[count]:
                raise AssertionError('INT2 candidate byte table mismatch')
            layer.mlp = candidate
            try: local = probe_error(layer,pilot)
            finally: layer.mlp = source
            pilot_rows.append((local,count,chosen,candidate))
        pilot_rows.sort(key=lambda row:(row[0],abs(table[row[1]]-desired)))
        finalists = pilot_rows[:3]
        reference = semantic_reference(model,i,selection,teacher=teacher)
        outcomes=[]
        for local,count,chosen,candidate in finalists:
            layer.mlp = candidate
            try:
                block_error = probe_error(layer,selection)
                kl = semantic_damage(model,i,selection,reference)
                mlp_error = mlp_damage(candidate,record)
            finally: layer.mlp = source
            detail = dict(layer=i,int2_channels=count,mlp_saved_bytes=table[count],
                          block_error=block_error,mlp_output_error=mlp_error,
                          quality_accepted=mlp_error<=settings.mlp_max_output_error,
                          pilot_error=local,**kl)
            outcomes.append((action_key(detail,block_error),chosen,candidate,detail))
        if not outcomes:raise ValueError('No finite V15 candidate')
        _,chosen,candidate,detail=min(outcomes,key=lambda row:row[0])
        layer.mlp=candidate
        candidate_details=[dict(row[3]) for row in outcomes]
        detail.update(original_channels=source.up_proj.out_features,
                      int2_fraction=len(chosen)/source.up_proj.out_features,
                      probe_split=probe_split,
                      candidates=candidate_details,
                      actual_model_bytes=tensor_bytes(model))
        rows.append(detail)
        memberships.append(dict(layer=i,indices=chosen))
        emit('commit_layer',layer=i,int2_channels=len(chosen),
             actual_model_bytes=detail['actual_model_bytes'],
             teacher_response_kl_increase=detail['teacher_response_kl_increase'])
        if getattr(guide,'gisp_all_options',False):
            guide.advance(model,i)
    after=sections(model)
    actual=1-after['total_bytes']/before['total_bytes']
    if after['total_bytes']>target or actual>settings.savings+settings.tolerance+1e-12:
        raise ValueError(f'V15 byte target mismatch: requested {settings.savings}, actual {actual}')
    return dict(version='stripv15',algorithm=ALGORITHM,settings=asdict(settings),
                before=before,after=after,requested_savings=settings.savings,
                actual_savings=actual,target_bytes=target,budget_met=True,
                quality_accepted=all(r['quality_accepted'] for r in rows),
                layers=rows,memberships=memberships,
                attention_saved_bytes=0,mlp_dimensions_preserved=True,
                calibration_protocol='task-derived complete answer options; training split only',
                compression_seconds=time.perf_counter()-start)
