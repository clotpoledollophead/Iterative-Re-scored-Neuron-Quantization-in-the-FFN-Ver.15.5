"""Opt-in cloned STRIPv11 split MLP with fused W4A16 and Gate/Up execution."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from accel.w4a16 import Linear, linear, swiglu


class Branch(nn.Module):
    def __init__(self,source):
        super().__init__()
        if not isinstance(source.act_fn,nn.SiLU) and 'silu' not in type(source.act_fn).__name__.lower():
            raise ValueError('Only SiLU/SwiGLU supported')
        if any(getattr(source,k,None) is not None for k in ('gate_bias','up_bias')):
            raise ValueError('Prototype requires bias-free Gate and Up')
        gate,up=source.gate_proj,source.up_proj
        self.quantized=hasattr(gate,'packed')
        if self.quantized:
            if gate.group_size!=up.group_size:
                raise ValueError('Gate and Up group sizes must match')
            self.in_features=gate.in_features;self.group_size=gate.group_size
            self.register_buffer('packed',torch.cat((gate.packed,up.packed)).contiguous())
            self.register_buffer('scales',torch.cat((gate.scales,up.scales)).contiguous())
            self.down=Linear(source.down_proj)
        else:
            self.register_buffer('values',torch.cat((gate.values,up.values)).contiguous())
            self.down=copy.deepcopy(source.down_proj)

    def forward(self,x):
        pair=(linear(x,self.packed,self.scales,self.in_features,self.group_size)
              if self.quantized else F.linear(x,self.values))
        return self.down(swiglu(pair))


class SplitMLP(nn.Module):
    def __init__(self,source):
        super().__init__()
        self.int4_mlp=Branch(source.int4_mlp)
        self.bf16_mlp=Branch(source.bf16_mlp)
        self.register_buffer('down_bias',None if source.down_bias is None else source.down_bias.detach().clone())

    def forward(self,x):
        y=self.int4_mlp(x)+self.bf16_mlp(x)
        return y if self.down_bias is None else y+self.down_bias
