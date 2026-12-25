"""V14-only packed kernels with runtime token count; avoid shape-by-shape JIT compilation."""
import torch
import triton as tr
import triton.language as tl

@tr.jit
def _gemm(X,W,S,Y,M,N:tl.constexpr,K:tl.constexpr,G:tl.constexpr,GROUPS:tl.constexpr,
          BITS:tl.constexpr,BM:tl.constexpr=16,BN:tl.constexpr=32,BK:tl.constexpr=64):
    m=tl.program_id(0)*BM+tl.arange(0,BM);n=tl.program_id(1)*BN+tl.arange(0,BN)
    kk=tl.arange(0,BK);acc=tl.full((BM,BN),0,tl.float32)
    for start in range(tr.cdiv(K,BK)):
        k=start*BK+kk
        x=tl.load(X+m[:,None]*K+k[None,:],(m[:,None]<M)&(k[None,:]<K),0)
        if BITS==4:
            packed=tl.load(W+n[None,:]*(GROUPS*G//2)+k[:,None]//2,(n[None,:]<N)&(k[:,None]<K),0)
            code=((packed>>((k[:,None]%2)*4))&15).to(tl.int32)-8
        else:code=tl.load(W+n[None,:]*(GROUPS*G)+k[:,None],(n[None,:]<N)&(k[:,None]<K),0).to(tl.int32)
        scale=tl.load(S+n[None,:]*GROUPS+k[:,None]//G,(n[None,:]<N)&(k[:,None]<K),0)
        acc+=tl.dot(x,(code.to(tl.float32)*scale).to(x.dtype))
    tl.store(Y+m[:,None]*N+n[None,:],acc,(m[:,None]<M)&(n[None,:]<N))


def linear(x,packed,scales,in_features,group_size,bits=4):
    if not x.is_cuda or x.dtype not in (torch.bfloat16,torch.float16):raise ValueError('CUDA BF16/FP16 required')
    if bits not in (4,8) or x.shape[-1]!=in_features:raise ValueError('Unsupported packed input')
    flat=x.reshape(-1,in_features).contiguous();n,groups=scales.shape
    out=torch.empty((len(flat),n),device=x.device,dtype=x.dtype)
    if flat.numel() and n:
        with torch.cuda.device(x.device):
            _gemm[(tr.cdiv(len(flat),16),tr.cdiv(n,32))](flat,packed,scales,out,len(flat),n,in_features,group_size,groups,bits)
    return out.reshape(*x.shape[:-1],n)
