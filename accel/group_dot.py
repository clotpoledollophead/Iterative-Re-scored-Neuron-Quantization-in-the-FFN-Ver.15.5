"""Packed W4A16 with per-group dot products before scaling (no activation quantization)."""
import torch
from torch import nn
import triton as tr
import triton.language as tl
from accel.w4a16 import swiglu

@tr.jit
def _gemm(X,W,S,R,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,GROUPS:tl.constexpr,
          ADD:tl.constexpr,BM:tl.constexpr=16,BN:tl.constexpr=32,BK:tl.constexpr=64):
    m=tl.program_id(0)*BM+tl.arange(0,BM)
    n=tl.program_id(1)*BN+tl.arange(0,BN)
    kk=tl.arange(0,BK)
    acc=tl.full((BM,BN),0,tl.float32)
    for group in range(GROUPS):
        k=group*64+kk
        x=tl.load(X+m[:,None]*K+k[None,:],(m[:,None]<M)&(k[None,:]<K),0)
        packed=tl.load(W+n[None,:]*(GROUPS*32)+k[:,None]//2,(n[None,:]<N)&(k[:,None]<K),0)
        q=(((packed >> ((k[:,None]%2)*4)) & 15).to(tl.int32)-8).to(x.dtype)
        partial=tl.dot(x,q)
        scale=tl.load(S+n*GROUPS+group,n<N,0)
        acc+=partial*scale[None,:]
    if ADD:
        # Preserve BF16 output rounding before branch addition.
        acc=acc.to(Y.dtype.element_ty).to(tl.float32)+tl.load(R+m[:,None]*N+n[None,:],(m[:,None]<M)&(n[None,:]<N),0)
    tl.store(Y+m[:,None]*N+n[None,:],acc,(m[:,None]<M)&(n[None,:]<N))


def linear(x,packed,scales,in_features,group_size=64,residual=None):
    if group_size!=64:raise ValueError('group-dot requires group_size=64')
    if not x.is_cuda or x.dtype not in (torch.bfloat16,torch.float16):raise ValueError('CUDA BF16/FP16 input required')
    if x.shape[-1]!=in_features or packed.dtype!=torch.uint8 or scales.dtype!=torch.float32:raise ValueError('Invalid input or packed types')
    n,groups=scales.shape
    if groups!=tr.cdiv(in_features,64) or packed.shape!=(n,groups,32):raise ValueError('Invalid packed shape')
    if not packed.is_contiguous() or not scales.is_contiguous():raise ValueError('Contiguous buffers required')
    if packed.device!=x.device or scales.device!=x.device:raise ValueError('Mismatched devices')
    flat=x.reshape(-1,in_features).contiguous()
    out=torch.empty((len(flat),n),device=x.device,dtype=x.dtype)
    if residual is not None:
        if residual.shape!=(*x.shape[:-1],n) or residual.device!=x.device or residual.dtype!=x.dtype:raise ValueError('Invalid residual')
        residual=residual.contiguous()
    if len(flat) and n:
        with torch.cuda.device(x.device):
            _gemm[(tr.cdiv(len(flat),16),tr.cdiv(n,32))](flat,packed,scales,flat if residual is None else residual,out,
                len(flat),n,in_features,groups,residual is not None)
    return out.reshape(*x.shape[:-1],n)


class Linear(nn.Module):
    def __init__(self,source):
        super().__init__();self.in_features=source.in_features;self.out_features=source.out_features;self.group_size=source.group_size
        self.register_buffer('packed',source.packed);self.register_buffer('scales',source.scales)
    def forward(self,x,residual=None):return linear(x,self.packed,self.scales,self.in_features,self.group_size,residual)


class SplitMLP(nn.Module):
    def __init__(self,source,fused_add=True):
        super().__init__()
        from accel.split_mlp import Branch
        self.bf16_mlp=Branch(source.bf16_mlp)
        gate,up=source.int4_mlp.gate_proj,source.int4_mlp.up_proj
        if any(getattr(source.int4_mlp,k,None) is not None for k in ('gate_bias','up_bias')):raise ValueError('Bias-free Gate/Up required')
        self.in_features=gate.in_features;self.group_size=gate.group_size;self.fused_add=fused_add
        self.register_buffer('packed',torch.cat((gate.packed,up.packed)).contiguous())
        self.register_buffer('scales',torch.cat((gate.scales,up.scales)).contiguous())
        self.down=Linear(source.int4_mlp.down_proj)
        self.register_buffer('down_bias',source.down_bias)
    def forward(self,x):
        bf=self.bf16_mlp(x)
        h=swiglu(linear(x,self.packed,self.scales,self.in_features,self.group_size))
        y=self.down(h,residual=bf) if self.fused_add else self.down(h)+bf
        return y if self.down_bias is None else y+self.down_bias
