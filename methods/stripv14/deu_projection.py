"""Project scored SVD DEUs back onto original executable coordinate/channel units."""
import torch
from .allocation import geometry


def projection(u,s,vh,inputs,weights,axis,coverage=.8,energy=None):
    if energy is None:energy=(((inputs@vh.T)*s).square()*weights[:,None]).sum(0)
    energy=energy.clamp_min(0);normalized=energy/energy.sum().clamp_min(1e-30)
    order=torch.argsort(normalized,descending=True,stable=True)
    count=min(len(order),int((normalized[order].cumsum(0)<coverage).sum())+1)
    high=torch.zeros(len(s),device=s.device,dtype=torch.bool);high[order[:count]]=True
    directions=u if axis=='output' else vh.T
    hi=directions[:,high].square()@normalized[high]
    lo=directions[:,~high].square()@normalized[~high]
    return hi+lo,dict(deu_scores=energy.cpu(),high_deu_mask=high.cpu(),high_projection=hi.cpu(),low_projection=lo.cpu(),singular=s.cpu())


@torch.no_grad()
def attention_projection(attn,record,coverage=.8):
    dim,nq,nkv=geometry(attn);device=attn.q_proj.weight.device
    x=record['x'].to(device).float();h=record['h'].to(device).float();w=record['weights'].to(device)
    qk=torch.zeros(dim,device=device);vo=torch.zeros(nkv,dim,device=device);diagnostics=[]
    for p,n in [('q',nq),('k',nkv),('v',nkv),('o',nq)]:
        weight=getattr(attn,p+'_proj').weight
        for head in range(n):
            block=weight[:,head*dim:(head+1)*dim] if p=='o' else weight[head*dim:(head+1)*dim]
            u,s,vh=torch.linalg.svd(block.float(),full_matrices=False)
            inputs=h[:,head*dim:(head+1)*dim] if p=='o' else x
            energy=(((inputs@vh.T)*s).square()*w[:,None]).sum(0)
            if p=='v':
                gain=sum((attn.o_proj.weight[:,qh*dim:(qh+1)*dim].float()@u).square().sum(0)
                    for qh in range(head*(nq//nkv),(head+1)*(nq//nkv)))
                energy*=gain
            importance,details=projection(u,s,vh,inputs,w,'input' if p=='o' else 'output',coverage,energy)
            if p in 'qk':qk+=importance
            else:vo[head//(nq//nkv) if p=='o' else head]+=importance
            diagnostics.append(dict(projection=p,head=head,**details))
    return dict(qk_scores=qk,vo_scores=vo,diagnostics=diagnostics,coverage=coverage)


@torch.no_grad()
def mlp_projection(mlp,record,coverage=.8):
    device=mlp.up_proj.weight.device;dtype=mlp.up_proj.weight.dtype
    x=record['mlp_x'].to(device=device,dtype=dtype);w=record['weights'].to(device)
    gate=mlp.act_fn(mlp.gate_proj(x)).float();z=(gate.to(dtype)*mlp.up_proj(x)).float()
    u,s,vh=torch.linalg.svd(mlp.up_proj.weight.float(),full_matrices=False)
    output_gain=mlp.down_proj.weight.float().square().sum(0)
    # Parentheses matter: gate and Down gain weight each channel's participation
    # in the Up DEU, then multiply its actual input-dependent detector amplitude.
    energy=(((x.float()@vh.T).square()*s.square())*((gate.square()*output_gain)@u.square())*w[:,None]).sum(0)
    up,up_detail=projection(u,s,vh,x.float(),w,'output',coverage,energy)
    del u,s,vh,energy
    u,s,vh=torch.linalg.svd(mlp.down_proj.weight.float(),full_matrices=False)
    down,down_detail=projection(u,s,vh,z,w,'input',coverage)
    return (up+down)/2,[dict(projection='mlp.up',head=0,**up_detail),dict(projection='mlp.down',head=0,**down_detail)]
