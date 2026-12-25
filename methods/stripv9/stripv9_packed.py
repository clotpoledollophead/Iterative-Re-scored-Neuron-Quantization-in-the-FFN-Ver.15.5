"""Two signed 5-bit magnitudes and one shared 4-bit exponent per 16-bit word."""
import torch
from torch import nn
from torch.nn import functional as F

from methods.stripv8.stripv8_packed import PackedLinear as PackedLinearBase, PackedLoRA, reference_linear

MAX_VALUE = 31 * 2**8
MIN_EXPONENT = -7
MAX_EXPONENT = 8


@torch.no_grad()
def quantize(weight, clip, axis):
    """Scale each output row, then quantize pairs along the intermediate axis."""
    if weight.ndim != 2 or axis not in (0, 1):
        raise ValueError('STRIPv9 expects a matrix and axis 0 or 1')
    weight = weight.float()
    if not 0 < clip <= 1 or not torch.isfinite(weight).all():
        raise ValueError('STRIPv9 requires finite weights and 0 < clip <= 1')
    scale = weight.abs().amax(1) * (clip / MAX_VALUE)
    scale = torch.where(scale > 0, scale, 1.0)
    values = (weight / scale[:, None]).clamp(-MAX_VALUE, MAX_VALUE).movedim(axis, -1)
    if values.shape[-1] % 2:
        values = F.pad(values, (0, 1))
    pairs = values.unflatten(-1, (-1, 2))
    maximum = pairs.abs().amax(-1)
    exponent = torch.ceil(torch.log2((maximum / 31).clamp_min(2.0**MIN_EXPONENT)))
    exponent = exponent.clamp(MIN_EXPONENT, MAX_EXPONENT).to(torch.int32)
    step = torch.exp2(exponent.float())
    magnitude = (pairs.abs() / step[..., None]).round().clamp(0, 31).to(torch.int32)
    sign = ((pairs < 0) & (magnitude != 0)).to(torch.int32)
    words = ((exponent - MIN_EXPONENT) << 12)
    words |= magnitude[..., 0] | (sign[..., 0] << 5)
    words |= (magnitude[..., 1] << 6) | (sign[..., 1] << 11)
    return words.to(torch.int16).movedim(-1, axis).contiguous(), scale


def swap_lanes(words):
    words = words.to(torch.int32) & 65535
    swapped = (words & 0xF000) | ((words & 63) << 6) | ((words >> 6) & 63)
    return swapped.to(torch.int16)


def unpack(words, axis, width):
    """Return normalized FP32 values. Row scales are applied by the linear."""
    words = words.movedim(axis, -1).to(torch.int32) & 65535
    step = torch.exp2(((words >> 12) + MIN_EXPONENT).float())
    first = (words & 31).float() * torch.where((words & 32) != 0, -1., 1.)
    second = ((words >> 6) & 31).float() * torch.where((words & 2048) != 0, -1., 1.)
    values = torch.stack((first, second), dim=-1) * step[..., None]
    return values.flatten(-2)[..., :width].movedim(-1, axis).contiguous()


class PackedLinear(PackedLinearBase):
    """Same packed-linear interface as v8, with a shared-exponent word format."""
    def __init__(self, original, axis, clip=1.0, backend='reference'):
        nn.Module.__init__(self)
        self.in_features, self.out_features = original.in_features, original.out_features
        self.axis, self.backend = axis, backend
        words, scale = quantize(original.weight, clip, axis)
        self.register_buffer('words', words)
        self.register_buffer('scale', scale)
        self.register_buffer('bias', original.bias.detach().clone() if original.bias is not None else None)

    def forward(self, x):
        if self.backend == 'triton' and not torch.is_grad_enabled():
            from methods.stripv9.stripv9_triton import packed_linear
            return packed_linear(x, self.words, self.scale, self.bias, self.out_features, self.axis)
        width = (self.out_features, self.in_features)[self.axis]
        values = unpack(self.words, self.axis, width)
        return reference_linear(x, values, self.scale, self.bias, self.axis)

    def recovery_parameters(self):
        # Gate has no adapter in the existing six-projection LoRA configuration.
        return ()
