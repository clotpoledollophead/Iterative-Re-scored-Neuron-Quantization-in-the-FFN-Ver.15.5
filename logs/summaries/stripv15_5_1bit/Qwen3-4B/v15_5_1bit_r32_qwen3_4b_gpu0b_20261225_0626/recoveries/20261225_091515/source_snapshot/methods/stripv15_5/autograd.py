"""Input derivatives for frozen packed linears; packed forward stays unchanged."""
from contextlib import contextmanager
import torch
from torch.nn import functional as F
from core.lowbit import PackedLowBitLinear

class _PackedInputGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,module,native_forward):
        ctx.module=module;ctx.input_dtype=x.dtype
        return native_forward(x)
    @staticmethod
    def backward(ctx,gradient):
        # Reconstruct only this layer during backward, rather than retaining all
        # dequantized matrices throughout the complete student forward pass.
        weight=ctx.module.weight(ctx.input_dtype)
        result=F.linear(gradient,weight.T.contiguous())
        return result,None,None

@contextmanager
def packed_input_gradients(model):
    restored=[]
    def wrap(module,native):
        return lambda x:_PackedInputGradient.apply(x,module,native)
    try:
        for module in model.modules():
            if isinstance(module,PackedLowBitLinear):
                native=module.forward;restored.append((module,native));module.forward=wrap(module,native)
        yield
    finally:
        for module,native in restored:module.forward=native
