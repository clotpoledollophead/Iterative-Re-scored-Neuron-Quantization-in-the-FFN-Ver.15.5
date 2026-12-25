"""STRIPv10 packed INT8 inference, ported from GEPQ/gepq_triton.py.

Same buffers and signature as the ver8 kernel. Two regimes:
  * few tokens (memory-bound, e.g. decoding): fused kernels that load each 16-bit
    word once and apply per-channel scales once to the FP32 accumulator.
    Up uses both lanes as two output channels (two accumulators); Down
    interleaves the lanes into one input tile and splits its long K across
    SPLIT_K programs so a 4096-wide output still fills the GPU;
  * many tokens (compute-bound, e.g. prefill / classification forward): unpack
    the words to a transient BF16 weight with a bandwidth-bound kernel and call
    cuBLAS. The result is bit-identical to the reference unpack-and-dequantize
    path; the transient weight is freed after the call (it raises peak memory by
    one projection, ~117 MB for Llama-3-8B, but is not stored).
"""
import torch
import triton
import triton.language as tl
from torch.nn import functional as F

FUSED_MAX_TOKENS = 16


SPLIT_K = {0: 1, 1: 8}  # small-batch Down has only N/BN output tiles; split its long K across programs


def _configs():
    shapes = [(16, 64, 128, 4, 4), (16, 64, 256, 4, 3), (16, 128, 128, 4, 4), (16, 128, 256, 8, 3),
              (16, 32, 256, 4, 4), (16, 32, 512, 4, 3)]
    return [triton.Config(dict(BM=bm, BN=bn, BK=bk), num_warps=w, num_stages=s) for bm, bn, bk, w, s in shapes]


@triton.jit
def _lanes(words):
    wide = words.to(tl.int32)
    return (wide << 24) >> 24, (wide << 16) >> 24  # sign-extended low / high byte


@triton.autotune(configs=_configs(), key=['M_BUCKET', 'N', 'K'])
@triton.jit
def _small_up_kernel(X, W, S, Y, M, N, K, M_BUCKET, stride_xm, stride_ym,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """words [ceil(N/2), K]; one load per word, lanes are output rows 2p and 2p+1. Y: FP32 [M, N]."""
    HALF: tl.constexpr = BN // 2
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    p = tl.program_id(1) * HALF + tl.arange(0, HALF)
    acc_low = tl.zeros((BM, HALF), tl.float32)
    acc_high = tl.zeros((BM, HALF), tl.float32)
    for start in range(0, K, BK):
        k = start + tl.arange(0, BK)
        x = tl.load(X + m[:, None] * stride_xm + k[None, :], (m[:, None] < M) & (k[None, :] < K), 0.0)
        words = tl.load(W + p[None, :] * K + k[:, None], (p[None, :] < (N + 1) // 2) & (k[:, None] < K), 0)
        low, high = _lanes(words)
        acc_low = tl.dot(x, low.to(x.dtype), acc_low)
        acc_high = tl.dot(x, high.to(x.dtype), acc_high)
    n_low, n_high = 2 * p, 2 * p + 1
    rows = m[:, None] < M
    tl.store(Y + m[:, None] * stride_ym + n_low[None, :],
             acc_low * tl.load(S + n_low, n_low < N, 0.0)[None, :], rows & (n_low[None, :] < N))
    tl.store(Y + m[:, None] * stride_ym + n_high[None, :],
             acc_high * tl.load(S + n_high, n_high < N, 0.0)[None, :], rows & (n_high[None, :] < N))


@triton.autotune(configs=_configs(), key=['M_BUCKET', 'N', 'K', 'SPLIT'])
@triton.jit
def _small_down_kernel(X, W, S, Y, M, N, K, M_BUCKET, stride_xm, SPLIT,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """words [N, ceil(K/2)]; lanes are input columns 2p and 2p+1. Y: FP32 partials [SPLIT, M, N]."""
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    split = tl.program_id(2)
    chunk = tl.cdiv(tl.cdiv(K, BK), SPLIT) * BK
    packed_cols = (K + 1) // 2
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(split * chunk, tl.minimum((split + 1) * chunk, K), BK):
        k = start + tl.arange(0, BK)
        x = tl.load(X + m[:, None] * stride_xm + k[None, :], (m[:, None] < M) & (k[None, :] < K), 0.0)
        p = start // 2 + tl.arange(0, BK // 2)
        words = tl.load(W + n[:, None] * packed_cols + p[None, :], (n[:, None] < N) & (p[None, :] < packed_cols), 0)
        low, high = _lanes(words)
        weight = tl.reshape(tl.join(low, high), (BN, BK))
        acc = tl.dot(x, tl.trans(weight.to(x.dtype)), acc)
    acc *= tl.load(S + n, n < N, 0.0)[None, :]
    tl.store(Y + (split * M + m[:, None]) * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))


@triton.jit
def _unpack_kernel(W, S, Out, N, K, AXIS: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    """Dense BF16 weight [N, K] = q * scale[:, None], rounded exactly like the reference path."""
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    if AXIS == 0:  # words [ceil(N/2), K]; rows r -> out rows 2r, 2r+1
        words = tl.load(W + r[:, None] * K + c[None, :], (r[:, None] < (N + 1) // 2) & (c[None, :] < K), 0)
        low, high = _lanes(words)
        row = 2 * r
        scale = tl.load(S + row, row < N, 0.0)
        tl.store(Out + row[:, None] * K + c[None, :], (low.to(tl.float32) * scale[:, None]).to(Out.dtype.element_ty),
                 (row[:, None] < N) & (c[None, :] < K))
        row = 2 * r + 1
        scale = tl.load(S + row, row < N, 0.0)
        tl.store(Out + row[:, None] * K + c[None, :], (high.to(tl.float32) * scale[:, None]).to(Out.dtype.element_ty),
                 (row[:, None] < N) & (c[None, :] < K))
    else:  # words [N, ceil(K/2)]; cols c -> out cols 2c, 2c+1
        words = tl.load(W + r[:, None] * ((K + 1) // 2) + c[None, :], (r[:, None] < N) & (c[None, :] < (K + 1) // 2), 0)
        low, high = _lanes(words)
        scale = tl.load(S + r, r < N, 0.0)[:, None]
        values = tl.reshape(tl.join(low, high), (BR, 2 * BC)).to(tl.float32) * scale
        col = tl.program_id(1) * (2 * BC) + tl.arange(0, 2 * BC)
        tl.store(Out + r[:, None] * K + col[None, :], values.to(Out.dtype.element_ty),
                 (r[:, None] < N) & (col[None, :] < K))


def unpack_weight(words, scale, width, depth, axis, dtype):
    out = torch.empty((width, depth), device=words.device, dtype=dtype)
    rows, cols = words.shape
    _unpack_kernel[(triton.cdiv(rows, 32), triton.cdiv(cols, 128))](words, scale, out, width, depth, axis,
                                                                     BR=32, BC=128, num_warps=4)
    return out


def packed_linear(x, words, scale, bias, width, axis):
    shape = (*x.shape[:-1], width)
    x2 = x.reshape(-1, x.shape[-1])
    rows, depth = x2.shape
    if rows > FUSED_MAX_TOKENS:
        return F.linear(x2, unpack_weight(words, scale, width, depth, axis, x.dtype), bias).reshape(shape)
    if not rows:
        return x.new_empty(shape)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    bucket = triton.next_power_of_2(rows)
    if axis == 0:
        output = torch.empty((rows, width), device=x.device, dtype=torch.float32)
        grid = lambda meta: (triton.cdiv(rows, meta['BM']), triton.cdiv(width, meta['BN']))
        _small_up_kernel[grid](x2, words, scale, output, rows, width, depth, bucket, x2.stride(0), output.stride(0))
    else:
        split = SPLIT_K[1]
        partial = torch.empty((split, rows, width), device=x.device, dtype=torch.float32)
        grid = lambda meta: (triton.cdiv(rows, meta['BM']), triton.cdiv(width, meta['BN']), split)
        _small_down_kernel[grid](x2, words, scale, partial, rows, width, depth, bucket, x2.stride(0), split)
        output = partial.sum(0)
    if bias is not None:
        output += bias.float()
    return output.to(x.dtype).reshape(shape)
