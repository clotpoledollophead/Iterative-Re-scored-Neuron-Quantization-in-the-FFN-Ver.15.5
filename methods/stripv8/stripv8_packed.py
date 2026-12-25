"""STRIPv8 packed E4M3FN weights with two-lane BF16 computation."""
import torch
from torch import nn
from torch.nn import functional as F


def quantize(weight, clip):
    weight = weight.float()
    if not 0 < clip <= 1 or not torch.isfinite(weight).all():
        raise ValueError('FP8 quantization requires finite weights and 0 < clip <= 1')
    scale = weight.abs().amax(1) * (clip / 448)
    scale = torch.where(scale > 0, scale, 1.0)
    values = (weight / scale[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return values, scale


def pack(values, axis):
    # Reinterpret FP8 storage bits before moving or padding bytes.
    values = values.view(torch.uint8).movedim(axis, -1)
    if values.size(-1) % 2:
        values = F.pad(values, (0, 1))
    values = values.to(torch.int32)
    words = values[..., ::2] | (values[..., 1::2] << 8)
    return words.to(torch.int16).movedim(-1, axis).contiguous()


def unpack(words, axis, width):
    words = words.movedim(axis, -1).to(torch.int32) & 65535
    lanes = torch.stack((words & 255, (words >> 8) & 255), dim=-1)
    bits = lanes.flatten(-2)[..., :width].to(torch.uint8)
    return bits.movedim(-1, axis).contiguous().view(torch.float8_e4m3fn)


def reference_linear(x, quantized, scale, bias, axis):
    weight = (quantized.float() * scale[:, None]).to(x.dtype)
    # FP32 reference reductions on BF16-rounded operands retain gradients to x.
    if axis == 0:
        first = F.linear(x.float(), weight[0::2].float())
        second = F.linear(x.float(), weight[1::2].float())
        if first.shape[-1] != second.shape[-1]:
            second = F.pad(second, (0, 1))
        output = torch.stack((first, second), dim=-1).flatten(-2)[..., :weight.shape[0]]
    else:
        first = F.linear(x[..., 0::2].float(), weight[:, 0::2].float())
        second = F.linear(x[..., 1::2].float(), weight[:, 1::2].float())
        output = first + second
    if bias is not None:
        output = output + bias.float()
    # Keep Down in FP32 until PackedLoRA adds its single adapter contribution.
    return output.to(x.dtype) if axis == 0 else output


class PackedLinear(nn.Module):
    def __init__(self, values, scale, axis, bias, backend):
        super().__init__()
        self.out_features, self.in_features = values.shape
        self.axis, self.backend = axis, backend
        self.register_buffer('words', pack(values, axis))
        self.register_buffer('scale', scale)
        self.register_buffer('bias', bias)

    def forward(self, x):
        if self.backend == 'triton' and not torch.is_grad_enabled():
            from methods.stripv8.stripv8_triton import packed_linear
            return packed_linear(x, self.words, self.scale, self.bias, self.out_features, self.axis)
        values = unpack(self.words, self.axis, (self.out_features, self.in_features)[self.axis])
        return reference_linear(x, values, self.scale, self.bias, self.axis)


class PackedLoRA(nn.Module):
    def __init__(self, base, original, recovery_rank, generator):
        super().__init__()
        self.base_layer = base
        self.a = original.lora_A['LORA']
        self.b = original.lora_B['LORA']
        self.scaling = original.scaling['LORA']
        self.in_features, self.out_features = base.in_features, base.out_features
        self.recovery_rank = recovery_rank
        if recovery_rank:
            options = dict(device=self.a.weight.device, dtype=self.a.weight.dtype, bias=False)
            self.recovery_a = nn.Linear(self.in_features, recovery_rank, **options)
            self.recovery_b = nn.Linear(recovery_rank, self.out_features, **options)
            with torch.no_grad():
                initial = torch.randn(self.recovery_a.weight.shape, generator=generator)
                self.recovery_a.weight.copy_(initial * 0.01)
                self.recovery_b.weight.zero_()

    def forward(self, x):
        output = self.base_layer(x)
        inputs = x.to(self.a.weight.dtype)
        update = self.b(self.a(inputs)) * self.scaling
        if self.recovery_rank:
            update = update + self.recovery_b(self.recovery_a(inputs))
        return (output + update).to(x.dtype)

    def recovery_parameters(self):
        if self.recovery_rank:
            return (*self.recovery_a.parameters(), *self.recovery_b.parameters())
        return (*self.a.parameters(), *self.b.parameters())
