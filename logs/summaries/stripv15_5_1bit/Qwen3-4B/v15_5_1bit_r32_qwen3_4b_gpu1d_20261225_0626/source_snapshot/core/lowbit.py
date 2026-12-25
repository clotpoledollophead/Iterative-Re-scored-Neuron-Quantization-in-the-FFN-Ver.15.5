"""Packed 1/2-bit linear weights shared by baseline and versioned methods."""
import torch
from torch import nn
from torch.nn import functional as F


class PackedLowBitLinear(nn.Module):
    """Groupwise signed binary/2-bit weights with FP32 scale per input group."""
    def __init__(self, weight, bits, group_size=64):
        super().__init__()
        if bits not in (1, 2) or group_size < 8 or group_size % (8 // bits):
            raise ValueError('Expected 1 or 2 bits and a byte-aligned group size')
        self.bits, self.group_size = bits, group_size
        self.out_features, self.in_features = weight.shape
        groups = (self.in_features + group_size - 1) // group_size
        blocks = F.pad(weight.detach().float(), (0, groups * group_size - self.in_features))
        blocks = blocks.reshape(self.out_features, groups, group_size)
        if bits == 1:
            scales = blocks.abs().mean(-1)
            codes = (blocks >= 0).to(torch.uint8)
        else:
            scales = blocks.abs().amax(-1) / 3
            safe = scales.masked_fill(scales == 0, 1)
            normalized = blocks / safe.unsqueeze(-1)
            codes = ((normalized > -2).byte() + (normalized > 0).byte()
                     + (normalized > 2).byte())
        self.register_buffer('scales', scales.contiguous())
        width = 8 // bits
        packed = codes[..., ::width].clone()
        for shift in range(1, width):
            packed |= codes[..., shift::width] << (bits * shift)
        self.register_buffer('packed', packed.contiguous())

    def weight(self, dtype=None):
        mask = (1 << self.bits) - 1
        codes = torch.stack([(self.packed >> shift) & mask
                             for shift in range(0, 8, self.bits)], -1).flatten(-2)
        values = codes.float() * 2 - (1 if self.bits == 1 else 3)
        values = (values * self.scales.unsqueeze(-1)).flatten(1)[:, :self.in_features]
        return values if dtype is None else values.to(dtype)

    def forward(self, x):
        if x.is_cuda:
            from accel.lowbit import linear
            return linear(x, self.packed, self.scales,
                          self.in_features, self.group_size, self.bits)
        return F.linear(x, self.weight(x.dtype))
