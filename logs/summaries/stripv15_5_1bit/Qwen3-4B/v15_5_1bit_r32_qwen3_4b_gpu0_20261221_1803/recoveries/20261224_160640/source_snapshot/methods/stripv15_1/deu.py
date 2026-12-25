"""Original-teacher DEU statistics and actual quantization perturbation scores."""
from pathlib import Path
import torch
from torch.nn import functional as F
from core.lowbit import PackedLowBitLinear
from .data import positions

@torch.no_grad()
def decompose(model,directory,rank=128,seed=0,emit=lambda **kw:None):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    paths=[]
    for i,layer in enumerate(model.model.layers):
        dest=directory/f'layer_{i}.pt';paths.append(dest)
        if dest.exists():continue
        emit(event='svd_layer',layer=i,rank=rank)
        w=layer.mlp.down_proj.weight.float();k=min(rank,min(w.shape));q=min(k+16,min(w.shape))
        with torch.random.fork_rng(devices=[w.device.index] if w.is_cuda else []):
            torch.manual_seed(seed);u,s,v=torch.svd_lowrank(w,q=q,niter=2)
        u=u[:,:k];s=s[:k];v=v[:,:k]
        residual=float(((w.square().sum()-s.square().sum()).clamp_min(0)/w.square().sum()).sqrt())
        torch.save(dict(u=u.cpu(),s=s.cpu(),v=v.cpu(),relative_residual=residual,
                       rank=k,oversampling=q-k,power_iterations=2,seed=seed),dest)
    return paths

def likelihood(model,ids,labels):
    hidden=model.model(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
    answer=(labels[0]!=-100).nonzero().flatten();answer=answer[answer>0]
    logits=model.lm_head(hidden[:,answer-1]).float()
    return logits.log_softmax(-1).gather(-1,labels[:,answer,None]).sum()

def teacher_statistics(model,guide,factors,emit=lambda **kw:None):
    """Frozen parameters; backward only through activations to original Down outputs."""
    device=next(model.parameters()).device;model.requires_grad_(False)
    observed=[]
    with torch.no_grad():
        for j,(ids,labels,_) in enumerate(guide.records):
            observed.append(likelihood(model,ids.to(device),labels.to(device)).cpu())
            if j%64==0:emit(event='teacher_likelihood',options_done=j,options_total=len(guide))
    groups={}
    for j in range(guide.fit_count):groups.setdefault(guide.sample_metadata(j)['option_group'],[]).append(j)
    coefficients={}
    for ids in groups.values():
        gold=next(j for j in ids if guide.records[j][2]);other=[j for j in ids if j!=gold]
        probs=torch.stack([observed[j] for j in other]).softmax(0)
        coefficients[gold]=1.
        coefficients.update({j:-float(p) for j,p in zip(other,probs)})
    # Factors are small enough to share on GPU during teacher extraction.
    fs=[{k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in torch.load(p,weights_only=True).items()} for p in factors]
    grads=[[] for _ in fs];relevance=[torch.zeros(len(f['s']),device=device) for f in fs]
    handles=[];current={};sample={}
    def before(i):
        def hook(module,args):sample[i]=args[0][0,current['pos']].detach().float()
        return hook
    def after(i):
        def hook(module,args,output):
            def backward(g):
                selected=g[0,current['pos']].detach().float();f=fs[i];z=sample.pop(i)
                c=((z@f['v'])*f['s'])*(selected@f['u'])
                relevance[i].add_(c.abs().sum(0));grads[i].append(selected.cpu())
            output.register_hook(backward)
        return hook
    def require_input(module,args,output):return output.requires_grad_(True)
    try:
        handles.append(model.model.embed_tokens.register_forward_hook(require_input))
        for i,layer in enumerate(model.model.layers):
            handles.extend([layer.mlp.down_proj.register_forward_pre_hook(before(i)),layer.mlp.down_proj.register_forward_hook(after(i))])
        for j,(ids,labels,_) in enumerate(guide.records[:guide.fit_count]):
            current['pos']=positions(labels,j).to(device)
            with torch.enable_grad():
                loss=likelihood(model,ids.to(device),labels.to(device))*coefficients[j]
                loss.backward()
            if j%32==0:emit(event='teacher_margin_backward',options_done=j,options_total=guide.fit_count)
    finally:
        for handle in handles:handle.remove()
    statistics=[]
    for i in range(len(fs)):
        a=relevance[i].cpu()/guide.fit_count
        g=torch.cat(grads[i]);assert len(g)==guide.fit_count
        statistics.append(dict(relevance=a,gradients=g,zero_relevance=bool(a.sum()==0),samples=len(g)))
    return statistics,dict(choice=True,observations=observed[guide.fit_count:],teacher_scope='original complete BF16 model')

@torch.no_grad()
def channel_scores(mlp,record,factor,statistics,lam=1.,mu=1.,bits=2):
    device=mlp.down_proj.weight.device;dtype=mlp.down_proj.weight.dtype
    x=record['mlp_x'].to(device);g=statistics['gradients'].to(device).float()
    if len(x)!=len(g):raise ValueError('Teacher gradient / progressive fit input mismatch')
    z=(mlp.act_fn(mlp.gate_proj(x))*mlp.up_proj(x)).float()
    qg=PackedLowBitLinear(mlp.gate_proj.weight,bits).weight(dtype)
    qu=PackedLowBitLinear(mlp.up_proj.weight,bits).weight(dtype)
    zq=(mlp.act_fn(F.linear(x,qg))*F.linear(x,qu)).float()
    d=mlp.down_proj.weight.float();dq=PackedLowBitLinear(mlp.down_proj.weight,bits).weight(dtype).float()
    a=z.square().mean(0);b=zq.square().mean(0);c=(z*zq).mean(0)
    base=(a*d.square().sum(0)+b*dq.square().sum(0)-2*c*(d*dq).sum(0)).clamp_min(0)
    u=factor['u'].to(device);r=statistics['relevance'].to(device)
    r=r/r.sum().clamp_min(1e-30)
    p=u.T@d;pq=u.T@dq
    spectral=(a*(r[:,None]*p.square()).sum(0)+b*(r[:,None]*pq.square()).sum(0)-2*c*(r[:,None]*p*pq).sum(0)).clamp_min(0)
    direct=torch.zeros_like(base)
    for start in range(0,len(x),64):
        sl=slice(start,start+64);gg=g[sl]
        delta=z[sl]*(gg@d)-zq[sl]*(gg@dq)
        direct+=(delta.square()/gg.square().sum(-1,keepdim=True).clamp_min(1e-30)).sum(0)/len(x)
    score=base+lam*d.shape[0]*spectral+mu*direct
    if not torch.isfinite(score).all():raise ValueError('Nonfinite DEU channel score')
    return torch.argsort(score,stable=True).cpu(),dict(score=score.cpu(),base=base.cpu(),spectral=spectral.cpu(),direct=direct.cpu())
