"""Fused packed 1/2-bit weight dequantization and BF16 GEMM for MLP baselines."""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def _gemm(X, W, S, Y, M, N: tl.constexpr, K: tl.constexpr,
          G: tl.constexpr, GROUPS: tl.constexpr, BITS: tl.constexpr,
          BM: tl.constexpr = 16, BN: tl.constexpr = 32, BK: tl.constexpr = 64):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    width = 8 // BITS
    for start in range(tr.cdiv(K, BK)):
        k = start * BK + kk
        x = tl.load(X + m[:, None] * K + k[None, :],
                    (m[:, None] < M) & (k[None, :] < K), 0)
        packed = tl.load(W + n[None, :] * (GROUPS * G // width) + k[:, None] // width,
                         (n[None, :] < N) & (k[:, None] < K), 0)
        codes = (packed >> ((k[:, None] % width) * BITS)) & ((1 << BITS) - 1)
        scale = tl.load(S + n[None, :] * GROUPS + k[:, None] // G,
                        (n[None, :] < N) & (k[:, None] < K), 0)
        signed = codes.to(tl.float32) * 2 - (1 if BITS == 1 else 3)
        acc += tl.dot(x, (signed * scale).to(x.dtype))
    tl.store(Y + m[:, None] * N + n[None, :], acc,
             (m[:, None] < M) & (n[None, :] < N))


def linear(x, packed, scales, in_features, group_size, bits):
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError('CUDA BF16/FP16 activations required')
    if bits not in (1, 2) or x.shape[-1] != in_features:
        raise ValueError('Invalid low-bit linear configuration')
    n, groups = scales.shape
    width = 8 // bits
    if (packed.shape != (n, groups, group_size // width)
            or groups != tr.cdiv(in_features, group_size)
            or packed.dtype != torch.uint8 or scales.dtype != torch.float32
            or packed.device != x.device or scales.device != x.device
            or not packed.is_contiguous() or not scales.is_contiguous()):
        raise ValueError('Invalid packed weights or scales')
    flat = x.reshape(-1, in_features).contiguous()
    out = torch.empty((len(flat), n), device=x.device, dtype=x.dtype)
    if flat.numel() and n:
        with torch.cuda.device(x.device):
            _gemm[(tr.cdiv(len(flat), 16), tr.cdiv(n, 32))](
                flat, packed, scales, out, len(flat), n, in_features,
                group_size, groups, bits)
    return out.reshape(*x.shape[:-1], n)
