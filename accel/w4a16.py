"""Fused packed W4 dequantization and A16 GEMM for STRIPv11's exact code format."""
import torch
from torch import nn
import triton as tr
import triton.language as tl


@tr.jit
def _gemm(X, W, S, Y, M:tl.constexpr, N:tl.constexpr, K:tl.constexpr,
          G:tl.constexpr, GROUPS:tl.constexpr, BM:tl.constexpr=16,
          BN:tl.constexpr=32, BK:tl.constexpr=64):
    m=tl.program_id(0)*BM+tl.arange(0,BM)
    n=tl.program_id(1)*BN+tl.arange(0,BN)
    kk=tl.arange(0,BK)
    acc=tl.full((BM,BN),0,tl.float32)
    for start in range(tr.cdiv(K,BK)):
        k=start*BK+kk
        x=tl.load(X+m[:,None]*K+k[None,:],(m[:,None]<M)&(k[None,:]<K),0)
        packed=tl.load(W+n[None,:]*(GROUPS*G//2)+k[:,None]//2,
                       (n[None,:]<N)&(k[:,None]<K),0)
        code=((packed >> ((k[:,None]%2)*4)) & 15).to(tl.int32)-8
        scale=tl.load(S+n[None,:]*GROUPS+k[:,None]//G,
                      (n[None,:]<N)&(k[:,None]<K),0)
        weight=(code.to(tl.float32)*scale).to(x.dtype)
        acc+=tl.dot(x,weight)
    tl.store(Y+m[:,None]*N+n[None,:],acc,(m[:,None]<M)&(n[None,:]<N))


def linear(x, packed, scales, in_features, group_size):
    if not x.is_cuda or x.dtype not in (torch.bfloat16,torch.float16):
        raise ValueError('CUDA BF16/FP16 activations required')
    if x.shape[-1]!=in_features or group_size<2 or group_size%2:
        raise ValueError('Invalid feature size or group size')
    if packed.dtype!=torch.uint8 or scales.dtype!=torch.float32:
        raise ValueError('Expected UINT8 packed codes and FP32 scales')
    n,groups=scales.shape
    if packed.shape!=(n,groups,group_size//2) or groups!=tr.cdiv(in_features,group_size):
        raise ValueError('Invalid packed shapes')
    if any(t.device!=x.device for t in (packed,scales)):
        raise ValueError('All tensors must share a CUDA device')
    if not packed.is_contiguous() or not scales.is_contiguous():
        raise ValueError('Packed weights and scales must be contiguous')
    flat=x.reshape(-1,in_features).contiguous()
    out=torch.empty((len(flat),n),device=x.device,dtype=x.dtype)
    if flat.numel() and n:
        with torch.cuda.device(x.device):
            _gemm[(tr.cdiv(len(flat),16),tr.cdiv(n,32))](
                flat,packed,scales,out,len(flat),n,in_features,group_size,groups)
    return out.reshape(*x.shape[:-1],n)


class Linear(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.in_features=source.in_features
        self.out_features=source.out_features
        self.group_size=source.group_size
        self.register_buffer('packed',source.packed.detach().clone())
        self.register_buffer('scales',source.scales.detach().clone())

    def forward(self,x):
        return linear(x,self.packed,self.scales,self.in_features,self.group_size)


@tr.jit
def _swiglu(P,Y,T:tl.constexpr,H:tl.constexpr,B:tl.constexpr):
    idx=tl.program_id(0)*B+tl.arange(0,B)
    row=idx//H; col=idx%H
    gate=tl.load(P+row*(2*H)+col,idx<T*H,0).to(tl.float32)
    up=tl.load(P+row*(2*H)+H+col,idx<T*H,0)
    # Match reference BF16/FP16 rounding after SiLU and after multiplication.
    act=(gate*tl.sigmoid(gate)).to(up.dtype)
    tl.store(Y+idx,act*up,idx<T*H)


def swiglu(pair):
    if pair.shape[-1]%2:
        raise ValueError('Expected concatenated Gate and Up outputs')
    pair=pair.contiguous()
    h=pair.shape[-1]//2
    out=torch.empty((*pair.shape[:-1],h),device=pair.device,dtype=pair.dtype)
    with torch.cuda.device(pair.device):
        _swiglu[(tr.cdiv(out.numel(),256),)](pair,out,out.numel()//h,h,256)
    return out
