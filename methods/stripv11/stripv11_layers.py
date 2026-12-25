"""Two disjoint narrow MLPs: one original-precision branch and one fully packed W4 branch."""
import torch
from torch import nn
from torch.nn import functional as F


class FixedLinear(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        self.register_buffer('values', weight.detach().clone().contiguous())

    def extra_repr(self):
        return f'in_features={self.in_features}, out_features={self.out_features}, dtype={self.values.dtype}'

    def weight(self, dtype=None):
        return self.values if dtype is None else self.values.to(dtype)

    def forward(self, x):
        return F.linear(x, self.weight(x.dtype))


class PackedW4Linear(nn.Module):
    """Signed symmetric [-7,7], two nibbles/byte; FP32 scale per row/input group.

    Reference execution dequantizes a weight matrix for its GEMM. Packed weight storage
    is real, but this is NOT a fused INT4 kernel or a promised latency improvement.
    """
    def __init__(self, weight, group_size=64, clip=1.0):
        super().__init__()
        if group_size < 2 or group_size % 2 or not 0 < clip <= 1:
            raise ValueError('W4 needs an even group size >=2 and clip in (0,1]')
        self.out_features, self.in_features = weight.shape
        self.group_size = group_size
        groups = (self.in_features + group_size - 1) // group_size
        padded = F.pad(weight.detach().float(), (0, groups*group_size-self.in_features))
        blocks = padded.reshape(self.out_features, groups, group_size)
        scale = blocks.abs().amax(-1) * (clip/7)
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        signed = (blocks/scale[..., None]).round().clamp(-7,7).to(torch.int8)
        code = (signed+8).to(torch.uint8)
        packed = (code[..., ::2] | (code[..., 1::2] << 4)).contiguous()
        self.register_buffer('packed', packed)
        self.register_buffer('scales', scale.contiguous())

    def extra_repr(self):
        return f'in_features={self.in_features}, out_features={self.out_features}, weight_bits=4, group_size={self.group_size}'

    def weight(self, dtype=None):
        low = self.packed & 15
        high = (self.packed >> 4) & 15
        signed = torch.stack((low,high),-1).flatten(-2).to(torch.int16)-8
        values = (signed.float()*self.scales[..., None]).reshape(self.out_features,-1)[:, :self.in_features]
        return values if dtype is None else values.to(dtype)

    def forward(self, x):
        return F.linear(x, self.weight(x.dtype))


def factor(weight, bits, group_size, clip):
    if bits == 4 and weight.numel():
        return PackedW4Linear(weight,group_size,clip)
    if bits != 16 and bits != 4:
        raise ValueError('Supported weight precisions are 4 and 16 (original dtype for reconstruction diagnostics)')
    return FixedLinear(weight)


class SmallMLP(nn.Module):
    """A complete narrow Gate/Up/Down MLP on a disjoint intermediate channel set."""
    def __init__(self, original, indices, bits, group_size=64, clip=1.0):
        super().__init__()
        idx=torch.tensor(indices,dtype=torch.long,device=original.up_proj.weight.device)
        self.intermediate_size=len(indices)
        self.hidden_size=original.up_proj.weight.shape[1]
        self.bits=bits
        self.gate_proj=factor(original.gate_proj.weight[idx,:],bits,group_size,clip)
        self.up_proj=factor(original.up_proj.weight[idx,:],bits,group_size,clip)
        self.down_proj=factor(original.down_proj.weight[:,idx],bits,group_size,clip)
        self.act_fn=original.act_fn
        self.register_buffer('gate_bias',None if original.gate_proj.bias is None else original.gate_proj.bias[idx].detach().clone())
        self.register_buffer('up_bias',None if original.up_proj.bias is None else original.up_proj.bias[idx].detach().clone())
        self.requires_grad_(False)

    def forward(self,x):
        gate=self.gate_proj(x)
        up=self.up_proj(x)
        if self.gate_bias is not None:gate=gate+self.gate_bias
        if self.up_bias is not None:up=up+self.up_bias
        return self.down_proj(self.act_fn(gate)*up)


class SplitPrecisionMLP(nn.Module):
    """Two independent narrow MLPs whose widths sum to the original width.

    Runtime: one branch has ALL THREE projection weights packed W4; the other
    retains original BF16 weights. quantize_format=False is ONLY the algebra
    reconstruction diagnostic, never a runtime precision fallback.
    """
    def __init__(self,original,int4_indices,group_size=64,clip=1.0,quantize_format=True):
        super().__init__()
        if quantize_format and original.up_proj.weight.dtype!=torch.bfloat16:
            raise ValueError('The runtime BF16/INT4 split requires BF16 original weights')
        width=original.up_proj.weight.shape[0]
        ids=list(map(int,int4_indices))
        if not ids or len(ids)>=width or len(set(ids))!=len(ids) or min(ids)<0 or max(ids)>=width:
            raise ValueError('INT4 channels must be a nonempty proper subset with no duplicates')
        chosen=set(ids)
        self.int4_indices=ids
        self.bf16_indices=[i for i in range(width) if i not in chosen]
        self.intermediate_size=width
        self.hidden_size=original.up_proj.weight.shape[1]
        self.int4_mlp=SmallMLP(original,self.int4_indices,4 if quantize_format else 16,group_size,clip)
        self.bf16_mlp=SmallMLP(original,self.bf16_indices,16,group_size,clip)
        self.register_buffer('down_bias',None if original.down_proj.bias is None else original.down_proj.bias.detach().clone())
        self.requires_grad_(False)

    def forward(self,x):
        result=self.int4_mlp(x)+self.bf16_mlp(x)
        return result if self.down_bias is None else result+self.down_bias


@torch.no_grad()
def svd(weight):
    options={'driver':'gesvd'} if weight.is_cuda else {}
    return torch.linalg.svd(weight.detach().float(),full_matrices=False,**options)


def tensor_bytes(model):
    """Physical registered model tensor storage, deduplicating tied storage.

    Excludes external teacher references and temporary dequantization workspaces.
    Includes persistent weights/scales and unchanged model parameters/buffers.
    """
    seen=set();total=0
    for t in list(model.parameters())+list(model.buffers()):
        if t.numel()==0:continue
        storage=t.untyped_storage()
        key=(str(t.device),storage.data_ptr())
        if key not in seen:
            seen.add(key);total+=storage.nbytes()
    return total
