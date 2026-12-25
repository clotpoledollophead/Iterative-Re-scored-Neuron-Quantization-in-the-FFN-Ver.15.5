"""V13 fused packed row dequantization/GEMM for V12 SVD components."""
import torch
import triton as tr
import triton.language as tl

@tr.jit
def _rows(X,C,S,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,W:tl.constexpr,G:tl.constexpr,
          B:tl.constexpr,TRANS:tl.constexpr,SIGNED:tl.constexpr,BM:tl.constexpr=16,BN:tl.constexpr=32,BK:tl.constexpr=64):
    m=tl.program_id(0)*BM+tl.arange(0,BM)
    n=tl.program_id(1)*BN+tl.arange(0,BN)
    kk=tl.arange(0,BK)
    acc=tl.full((BM,BN),0,tl.float32)
    for start in range(tr.cdiv(K,BK)):
        k=start*BK+kk
        x=tl.load(X+m[:,None]*K+k[None,:],(m[:,None]<M)&(k[None,:]<K),0)
        if TRANS:
            row=k[:,None];col=n[None,:]
        else:
            row=n[None,:];col=k[:,None]
        mask=(k[:,None]<K)&(n[None,:]<N)
        if B==16:
            weight=tl.load(C+row*W+col,mask,0)
        else:
            code=tl.load(C+row*(G*64//(8//B))+col//(8//B),mask,0)
            if SIGNED:
                z=code.to(tl.int32)
            else:
                z=((code >> ((col%(8//B))*B)) & ((1<<B)-1)).to(tl.int32)-((1<<(B-1))-1)
            scale=tl.load(S+row*G+col//64,mask,0)
            weight=z.to(tl.float32)*scale
        acc+=tl.dot(x,weight.to(x.dtype))
    tl.store(Y+m[:,None]*N+n[None,:],acc,(m[:,None]<M)&(n[None,:]<N))

def linear(x, rows, transpose=False):
    k=x.shape[-1]
    n=rows.width if transpose else len(rows.codes)
    flat=x.reshape(-1,k).contiguous()
    y=torch.empty((len(flat),n),device=x.device,dtype=x.dtype)
    scale=rows.codes if rows.bits==16 else rows.scale
    _rows[(tr.cdiv(len(flat),16),tr.cdiv(n,32))](flat,rows.codes,scale,y,len(flat),n,k,
        rows.width,tr.cdiv(rows.width,64),rows.bits,transpose,getattr(rows,'signed',False))
    return y.reshape(*x.shape[:-1],n)

class Projection(torch.nn.Module):
    def __init__(self,source):
        super().__init__();self.groups=source.groups
        self.register_buffer('bias',source.bias)
    def forward(self,x):
        result=0
        for g in self.groups:
            h=linear(x,g.right)
            result=result+linear(h*g.sigma,g.left,True)
        return result if self.bias is None else result+self.bias

class W8Linear(torch.nn.Module):
    def __init__(self,source):
        super().__init__()
        self.in_features=source.in_features;self.out_features=source.out_features
        self.width=source.in_features;self.bits=8;self.signed=True
        self.register_buffer('codes',source.codes)
        self.register_buffer('scale',source.scales)
    def forward(self,x):return linear(x,self)
