"""Inference-only packed E4M3FN linear with BF16 operands and FP32 reductions."""
import torch
import triton
import triton.language as tl


@triton.jit
def _decode(bits):
    exponent = (bits >> 3) & 15
    mantissa = bits & 7
    magnitude = tl.where(exponent == 0, mantissa.to(tl.float32) * (2.0 ** -9),
                         (8 + mantissa).to(tl.float32) * tl.exp2(exponent.to(tl.float32) - 10))
    return tl.where((bits & 128) != 0, -magnitude, magnitude)


@triton.jit
def _linear(X, W, S, Bias, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
            AXIS: tl.constexpr, HAS_BIAS: tl.constexpr, BM: tl.constexpr,
            BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    lanes = tl.arange(0, BK)
    scale = tl.load(S + n, n < N, 0)
    first = tl.full((BM, BN), 0, tl.float32)
    if AXIS == 0:
        # Up rows retain their own gate and output lane.
        for start in range(tl.cdiv(K, BK)):
            k = start * BK + lanes
            x = tl.load(X + m[:, None] * K + k[None, :],
                        (m[:, None] < M) & (k[None, :] < K), 0)
            offset = (n[None, :] // 2) * K + k[:, None]
            words = tl.load(W + offset, (k[:, None] < K) & (n[None, :] < N), 0).to(tl.int32)
            bits = (words >> ((n[None, :] % 2) * 8)) & 255
            weight = (_decode(bits) * scale[None, :]).to(x.dtype)
            first = tl.dot(x, weight, first, input_precision='ieee')
        output = first
    else:
        second = tl.full((BM, BN), 0, tl.float32)
        for start in range(tl.cdiv(tl.cdiv(K, 2), BK)):
            pair = start * BK + lanes
            offset = n[None, :] * tl.cdiv(K, 2) + pair[:, None]
            words = tl.load(W + offset, (pair[:, None] < tl.cdiv(K, 2)) & (n[None, :] < N), 0).to(tl.int32)
            x0 = tl.load(X + m[:, None] * K + (2 * pair[None, :]),
                         (m[:, None] < M) & (2 * pair[None, :] < K), 0)
            x1 = tl.load(X + m[:, None] * K + (2 * pair[None, :] + 1),
                         (m[:, None] < M) & (2 * pair[None, :] + 1 < K), 0)
            # Reading the high byte is equivalent to swapping then reading low.
            w0 = (_decode(words & 255) * scale[None, :]).to(x0.dtype)
            w1 = (_decode((words >> 8) & 255) * scale[None, :]).to(x1.dtype)
            first = tl.dot(x0, w0, first, input_precision='ieee')
            second = tl.dot(x1, w1, second, input_precision='ieee')
        output = first + second
    if HAS_BIAS:
        output += tl.load(Bias + n, n < N, 0)[None, :]
    tl.store(Y + m[:, None] * N + n[None, :], output,
             (m[:, None] < M) & (n[None, :] < N))


def packed_linear(x, words, scale, bias, width, axis):
    shape = (*x.shape[:-1], width)
    x = x.reshape(-1, x.shape[-1]).contiguous()
    output_dtype = x.dtype if axis == 0 else torch.float32
    output = torch.empty(shape, device=x.device, dtype=output_dtype)
    if x.shape[0]:
        grid = (triton.cdiv(x.shape[0], 16), triton.cdiv(width, 32))
        _linear[grid](x, words, scale, bias if bias is not None else scale, output,
                      x.shape[0], width, x.shape[1], axis, bias is not None, 16, 32, 32)
    return output
