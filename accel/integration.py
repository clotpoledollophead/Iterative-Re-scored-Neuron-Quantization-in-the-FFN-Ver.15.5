"""Temporary inference acceleration; restore reference modules after evaluation."""
from contextlib import contextmanager
import torch

@contextmanager
def accelerated(model, enabled=True, w4_backend='tile_dequant'):
    from methods.stripv11.stripv11_layers import SplitPrecisionMLP, PackedW4Linear
    from methods.stripv12.stripv12_runtime import Projection as ReferenceProjection
    from accel.split_mlp import SplitMLP
    from accel.w4a16 import Linear
    from accel.component import Projection,W8Linear
    from mlp_baselines import W8Linear as ReferenceW8
    if w4_backend not in ('tile_dequant','group_dot','group_dot_fused_add'):
        raise ValueError('Unknown W4 backend')
    if w4_backend!='tile_dequant':
        from accel.group_dot import Linear as GroupLinear,SplitMLP as GroupSplit
        Linear=GroupLinear
        SplitMLP=lambda source: GroupSplit(source,fused_add=w4_backend=='group_dot_fused_add')
    replacements=[]
    report=dict(enabled=enabled,w4_backend=w4_backend,split_mlps=0,packed_linears=0,int8_linears=0,svd_projections=0,
                dense_bf16='PyTorch GEMM',int8_baseline='fused packed INT8 dequantization and GEMM')
    try:
        if enabled:
            blocked=[]
            for name,module in list(model.named_modules()):
                if any(name==p or name.startswith(p+'.') for p in blocked):continue
                cls=None;key=None
                if isinstance(module,SplitPrecisionMLP):cls,key=SplitMLP,'split_mlps'
                elif isinstance(module,PackedW4Linear):cls,key=Linear,'packed_linears'
                elif isinstance(module,ReferenceProjection):cls,key=Projection,'svd_projections'
                elif isinstance(module,ReferenceW8):cls,key=W8Linear,'int8_linears'
                if cls:
                    parent,_,child=name.rpartition('.')
                    owner=model.get_submodule(parent)
                    fast=cls(module)
                    setattr(owner,child,fast)
                    replacements.append((owner,child,module));blocked.append(name);report[key]+=1
        yield report
    finally:
        for owner,child,module in reversed(replacements):setattr(owner,child,module)
