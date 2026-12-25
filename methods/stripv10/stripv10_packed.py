"""GEPQ ver8-INT8+ storage: two signed INT8 weights per INT16 word.

Scales are FP32 per output row; activations and dense GEMMs remain BF16.
This format is independent of STRIPv8's current FP8 and STRIPv9's shared exponent.
"""
import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def quantize(weight, clip=1.0):
    if not 0 < clip <= 1:
        raise ValueError('INT8 clipping must be in (0, 1]')
    weight = weight.float()
    scale = weight.abs().amax(dim=1) * (clip / 127)
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    return torch.round(weight / scale[:, None]).clamp(-127, 127).to(torch.int8), scale


def pack(q, axis):
    if axis not in (0, 1) or q.dtype != torch.int8 or q.ndim != 2:
        raise ValueError('Expected a two-dimensional INT8 matrix and axis 0 or 1')
    if q.shape[axis] % 2:
        q = F.pad(q, (0, int(axis == 1), 0, int(axis == 0)))
    low, high = (q[::2], q[1::2]) if axis == 0 else (q[:, ::2], q[:, 1::2])
    return ((low.to(torch.int16) & 255) | ((high.to(torch.int16) & 255) << 8)).contiguous()


def unpack(words, rows, columns, axis):
    low, high = words.to(torch.int8), (words >> 8).to(torch.int8)
    if axis == 0:
        return torch.stack((low, high), dim=1).flatten(0, 1)[:rows, :columns]
    return torch.stack((low, high), dim=-1).flatten(1, 2)[:rows, :columns]


def reference_linear(x, q, scale, bias):
    return F.linear(x, (q.float() * scale[:, None]).to(x.dtype), bias)


class PackedLinear(nn.Module):
    def __init__(self, q, scale, axis, bias=None, backend='reference'):
        super().__init__()
        self.out_features, self.in_features = q.shape
        self.axis, self.backend = axis, backend
        self.register_buffer('words', pack(q, axis))
        self.register_buffer('scale', scale.detach().contiguous())
        self.register_buffer('bias', None if bias is None else bias.detach().clone())

    def forward(self, x):
        # The deployment kernel has no autograd implementation. Reference mode
        # preserves input gradients if this frozen layer is used in another graph.
        if self.backend == 'triton' and x.is_cuda and not (torch.is_grad_enabled() and x.requires_grad):
            from methods.stripv10.stripv10_triton import packed_linear
            return packed_linear(x, self.words, self.scale, self.bias, self.out_features, self.axis)
        q = unpack(self.words, self.out_features, self.in_features, self.axis)
        return reference_linear(x, q, self.scale, self.bias)


class PackedEmbedding(nn.Module):
    """Dequantize only selected vocabulary rows, never the complete table."""
    def __init__(self, embedding):
        super().__init__()
        q, scale = quantize(embedding.weight)
        self.num_embeddings, self.embedding_dim = q.shape
        self.padding_idx, self.dtype = embedding.padding_idx, embedding.weight.dtype
        self.register_buffer('words', pack(q, 1))
        self.register_buffer('scale', scale)

    def forward(self, ids):
        words = F.embedding(ids, self.words)
        low, high = words.to(torch.int8), (words >> 8).to(torch.int8)
        q = torch.stack((low, high), dim=-1).flatten(-2)[..., :self.embedding_dim]
        return (q.float() * F.embedding(ids, self.scale[:, None])).to(self.dtype)

    def tied_linear(self, backend):
        # Share the compressed table with a tied LM head, including its scales.
        layer = PackedLinear.__new__(PackedLinear)
        nn.Module.__init__(layer)
        layer.out_features, layer.in_features = self.num_embeddings, self.embedding_dim
        layer.axis, layer.backend = 1, backend
        layer.register_buffer('words', self.words)
        layer.register_buffer('scale', self.scale)
        layer.register_buffer('bias', None)
        return layer
