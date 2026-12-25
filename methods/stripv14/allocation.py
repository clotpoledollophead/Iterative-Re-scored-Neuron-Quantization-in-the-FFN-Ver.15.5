"""Head-local source-DEU masks, legal reduced attention compilation, and exact byte budgets."""
import math,heapq
import torch
from .layers import ReducedAttention,HeadNorm,frozen_linear


def geometry(attn):
    dim=attn.head_dim;q=attn.q_proj.out_features//dim;kv=attn.k_proj.out_features//dim
    if dim%2 or q%kv:raise ValueError('V14 requires even rotary widths and integral GQA groups')
    return dim,q,kv


@torch.no_grad()
def deu_specs(attn,record,layer):
    dim,nq,nkv=geometry(attn);device=attn.q_proj.weight.device
    x=record['x'].to(device).float();h=record['h'].to(device).float();w=record['weights'].to(device)
    specs=[]
    for proj,heads in [('q',nq),('k',nkv),('v',nkv),('o',nq)]:
        weight=getattr(attn,proj+'_proj').weight
        for head in range(heads):
            block=weight[:,head*dim:(head+1)*dim] if proj=='o' else weight[head*dim:(head+1)*dim]
            u,s,vh=torch.linalg.svd(block.float(),full_matrices=False)
            inputs=h[:,head*dim:(head+1)*dim] if proj=='o' else x
            energy=(((inputs@vh.T)*s).square()*w[:,None]).sum(0)
            if proj=='v':
                metric=torch.zeros_like(energy)
                for qh in range(head*(nq//nkv),(head+1)*(nq//nkv)):
                    o=attn.o_proj.weight[:,qh*dim:(qh+1)*dim].float()
                    metric+=(o@u).square().sum(0)
                energy*=metric
            # Dimensionless per-head projection risk; full compiled probes validate interactions.
            risk=energy/energy.sum().clamp_min(1e-30)
            specs.append(dict(layer=layer,projection=proj,head=head,rank=len(s),scores=risk.cpu().tolist(),
                keep=list(range(len(s))),singular=s.cpu().tolist()))
    return specs


def select_deus(specs,fraction,min_rank=16):
    total=sum(s['rank'] for s in specs);target=round(total*fraction)
    remaining=[s['rank'] for s in specs]
    minimum=[max(1,min(min_rank,s['rank']//2)) for s in specs]
    if target>sum(a-b for a,b in zip(remaining,minimum)):raise ValueError('Attention DEU quota exceeds rank bounds')
    candidates=sorted((score,j,i) for j,s in enumerate(specs) for i,score in enumerate(s['scores']))
    deleted=[set() for _ in specs];n=0
    for _,j,i in candidates:
        if n==target:break
        if remaining[j]>minimum[j]:deleted[j].add(i);remaining[j]-=1;n+=1
    if n!=target:raise AssertionError('Source-DEU quota not achieved')
    for s,remove in zip(specs,deleted):s['keep']=[i for i in range(s['rank']) if i not in remove]
    by_projection={p:dict(original=sum(s['rank'] for s in specs if s['projection']==p),
        removed=sum(s['rank']-len(s['keep']) for s in specs if s['projection']==p)) for p in 'qkvo'}
    return dict(original=total,requested_removed=total*fraction,removed=n,actual_fraction=n/total,
        rounding_error_components=n-total*fraction,by_projection=by_projection)


def width_for(value,original,alignment=16,minimum=32):
    unit=min(alignment,max(2,original//2));unit=max(2,unit-unit%2)
    lower=min(original,max(2,min(minimum,original//2)))
    return min(original,max(lower,math.ceil(value/unit)*unit))


@torch.no_grad()
def compile_attention(attn,record,specs,*,alignment=16,min_dim=32,couple=True,temperature=True,value_policy='weighted',score_dim=None,value_dim=None,decomposition_cache=None,coordinate_selection=None):
    dim,nq,nkv=geometry(attn);d=attn.q_proj.in_features;device=attn.q_proj.weight.device;dtype=attn.q_proj.weight.dtype
    lookup={(s['projection'],s['head']):s for s in specs}
    qk=[len(s['keep']) for s in specs if s['projection'] in 'qk']
    vo=[len(s['keep']) for s in specs if s['projection'] in 'vo']
    rq=width_for(sum(qk)/len(qk),dim,alignment,min_dim);rv=width_for(sum(vo)/len(vo),dim,alignment,min_dim)
    if couple:rq=rv=width_for((sum(qk)+sum(vo))/(len(qk)+len(vo)),dim,alignment,min_dim)
    if score_dim is not None:rq=int(score_dim)
    if value_dim is not None:rv=int(value_dim)
    if rq%2 or not 2<=rq<=dim or not 1<=rv<=dim:raise ValueError('Invalid explicit attention dimensions')
    def masked(proj,head):
        weight=getattr(attn,proj+'_proj').weight
        block=weight[:,head*dim:(head+1)*dim] if proj=='o' else weight[head*dim:(head+1)*dim]
        spec=lookup[(proj,head)]
        key=(proj,head)
        if decomposition_cache is not None and key in decomposition_cache:
            return decomposition_cache[key]
        ids=spec['keep']
        if coordinate_selection is not None:
            if len(ids)!=min(block.shape):raise ValueError('DEU-projected coordinate pruning must not also truncate source DEUs')
            result,u=block.float(),None
        elif proj!='v' and len(ids)==min(block.shape):
            # Full source masks need no Q/K/O SVD; only V uses its left basis.
            result,u=block.float(),None
        else:
            u,s,vh=torch.linalg.svd(block.float(),full_matrices=False)
            result=block.float() if len(ids)==len(s) else (u[:,ids]*s[ids])@vh[ids]
        if decomposition_cache is not None:decomposition_cache[key]=(result,u)
        return result,u
    matrices={};bases={}
    for proj,heads in [('q',nq),('k',nkv),('v',nkv),('o',nq)]:
        blocks=[]
        for head in range(heads):
            weight,u=masked(proj,head);blocks.append(weight)
            if proj=='v':bases[head]=u
        matrices[proj]=blocks
    x=record['x'].to(device).float();w=record['weights'].to(device)
    energy=torch.zeros(dim,device=device)
    for proj in ['q','k']:
        for weight in matrices[proj]:energy+=((x@weight.T).square()*w[:,None]).sum(0)
    if coordinate_selection is not None:energy=coordinate_selection['qk_scores'].to(device)
    pair_energy=energy[:dim//2]+energy[dim//2:]
    pairs=sorted(torch.argsort(pair_energy,descending=True,stable=True)[:rq//2].tolist())
    coords=pairs+[i+dim//2 for i in pairs]
    qweights=torch.cat([m[coords] for m in matrices['q']]).to(dtype)
    kweights=torch.cat([m[coords] for m in matrices['k']]).to(dtype)
    pv=[];vweights=[];oweights=[]
    value_errors=[]
    for group in range(nkv):
        v=matrices['v'][group];keep=lookup[('v',group)]['keep']
        if rv==dim:P=torch.eye(dim,device=device)
        elif coordinate_selection is not None:
            ids=torch.argsort(coordinate_selection['vo_scores'][group],descending=True,stable=True)[:rv].sort().values
            P=torch.eye(dim,device=device)[:,ids]
        elif len(keep)<=rv:
            extra=[j for j in range(dim) if j not in keep][:rv-len(keep)]
            P=bases[group][:,keep+extra]
        elif value_policy=='weighted':
            values=x@v.T;cov=values.T@(values*w[:,None])
            metric=sum(matrices['o'][h].T@matrices['o'][h] for h in range(group*(nq//nkv),(group+1)*(nq//nkv)))
            score=cov@metric@cov;score=(score+score.T)/2
            _,directions=torch.linalg.eigh(score)
            P=directions[:,-rv:]
        else:P=bases[group][:,keep[:rv]]
        pv.append(P);vweights.append(P.T@v)
        original_values=x@v.T;reconstructed=(original_values@P)@P.T
        value_errors.append(float((original_values-reconstructed).square().sum()/original_values.square().sum().clamp_min(1e-30)))
    for head in range(nq):oweights.append(matrices['o'][head]@pv[head//(nq//nkv)])
    def selected_bias(proj,heads):
        bias=getattr(attn,proj+'_proj').bias
        if bias is None:return None
        return torch.cat([bias[h*dim:(h+1)*dim][coords] for h in range(heads)])
    vb=None
    if attn.v_proj.bias is not None:vb=torch.cat([pv[g].T@attn.v_proj.bias[g*dim:(g+1)*dim].float() for g in range(nkv)]).to(dtype)
    def norm(name):
        source=getattr(attn,name,None)
        if source is None:return None
        eps=getattr(source,'variance_epsilon',getattr(source,'eps',1e-6))
        gain=source.weight[coords].detach().clone()
        if score_dim is not None and rq<dim:
            # Removing coordinates changes RMSNorm's denominator. Calibrate the
            # shared coordinate gains to the original normalized Q/K outputs.
            projection=attn.q_proj if name=='q_norm' else attn.k_proj
            heads=nq if name=='q_norm' else nkv
            full=projection(x.to(dtype)).view(-1,heads,dim)
            target=source(full)[...,coords].float()
            selected=full[...,coords].float()
            unit=selected*torch.rsqrt(selected.square().mean(-1,keepdim=True)+eps)
            weights=w[:,None,None]
            fitted=(weights*unit*target).sum((0,1))/(weights*unit.square()).sum((0,1)).clamp_min(1e-20)
            denominator=torch.where(gain.float().abs()>1e-12,gain.float(),torch.ones_like(gain.float()))
            ratio=(fitted/denominator).clamp(.5,2.)
            gain=(gain.float()*ratio).to(dtype)
        return HeadNorm(gain,eps)
    result=ReducedAttention(frozen_linear(qweights,selected_bias('q',nq)),
        frozen_linear(kweights,selected_bias('k',nkv)),frozen_linear(torch.cat(vweights).to(dtype),vb),
        frozen_linear(torch.cat(oweights,dim=1).to(dtype),attn.o_proj.bias),heads=nq,kv_heads=nkv,
        original_head_dim=dim,rope_indices=coords,layer_idx=attn.layer_idx,
        scaling=attn.scaling,q_norm=norm('q_norm'),k_norm=norm('k_norm'),sliding_window=getattr(attn,'sliding_window',getattr(attn.config,'sliding_window',None) if getattr(attn.config,'model_type',None)=='mistral' else None))
    beta=1.
    if temperature:
        # Fit only finite causal score entries within each original guide example.
        def rotated(q,k,cos,sin):
            def rot(t):a,b=t.chunk(2,-1);return torch.cat((-b,a),-1)
            return q*cos[:,None]+rot(q)*sin[:,None],k*cos[:,None]+rot(k)*sin[:,None]
        native_x=x.to(dtype)
        tq=attn.q_proj(native_x).view(-1,nq,dim);tk=attn.k_proj(native_x).view(-1,nkv,dim)
        if hasattr(attn,'q_norm'):tq=attn.q_norm(tq)
        if hasattr(attn,'k_norm'):tk=attn.k_norm(tk)
        sq=result.q_norm(result.q_proj(native_x).view(-1,nq,rq));sk=result.k_norm(result.k_proj(native_x).view(-1,nkv,rq))
        cos=record['cos'].to(device);sin=record['sin'].to(device)
        tq,tk=rotated(tq,tk,cos,sin);sq,sk=rotated(sq,sk,cos[:,coords],sin[:,coords])
        tk=tk.repeat_interleave(nq//nkv,1);sk=sk.repeat_interleave(nq//nkv,1)
        teacher=torch.einsum('nhd,mhd->hnm',tq.float(),tk.float())
        student=torch.einsum('nhd,mhd->hnm',sq.float(),sk.float())
        examples=record['example'].to(device);positions=record['positions'].to(device)
        mask=(examples[:,None]==examples[None,:])&(positions[:,None]>=positions[None,:])
        a=student[:,mask];b=teacher[:,mask]
        beta=float(((a*b).sum()/a.square().sum().clamp_min(1e-30)).clamp(.5,2.))
        if isinstance(result.q_norm,HeadNorm):result.q_norm.weight.mul_(beta)
        else:
            result.q_proj.weight.mul_(beta)
            if result.q_proj.bias is not None:result.q_proj.bias.mul_(beta)
    metadata=dict(layer=attn.layer_idx,original_head_dim=dim,score_dim=rq,value_dim=rv,
        original_q_heads=nq,original_kv_heads=nkv,temperature_gain=beta,
        value_projection_relative_squared_errors=value_errors,projection_policy=value_policy,
        source_deus={p:dict(original=sum(s['rank'] for s in specs if s['projection']==p),
            removed=sum(s['rank']-len(s['keep']) for s in specs if s['projection']==p)) for p in 'qkvo'})
    if coordinate_selection is not None:
        metadata.update(coordinate_selection='DEU energy projected onto original rows/columns; no source-DEU deletion',
            retained_qk_coordinates=coords,retained_vo_coordinates=[p.abs().argmax(0).cpu().tolist() for p in pv],
            deu_high_energy_coverage=coordinate_selection['coverage'])
    return result,metadata


def plan_mlp(records,layers,required_saving,*,alignment=128,min_fraction=.25,tolerance_bytes=0):
    """Least-risk channel bundles; shrink the bundle near the exact byte boundary."""
    info=[];heap=[];remaining=float(required_saving)
    for i,layer in enumerate(layers):
        record=records[i];z=record['z'].float();w=record['weights']
        energy=(z.square()*w[:,None]).sum(0)*layer.mlp.down_proj.weight.detach().float().square().sum(0).cpu()
        denom=record['mlp_y'].float().square().sum(-1).mul(w).sum().clamp_min(1e-30)
        risk=energy/denom;order=torch.argsort(risk,stable=True).tolist()
        m=layer.mlp.up_proj.out_features;minimum=max(1,math.ceil(m*min_fraction))
        channel_bytes=sum(p.weight.element_size()*(p.in_features if name!='down_proj' else p.out_features)
            +(p.bias.element_size() if p.bias is not None and name!='down_proj' else 0)
            for name,p in [('gate_proj',layer.mlp.gate_proj),('up_proj',layer.mlp.up_proj),('down_proj',layer.mlp.down_proj)])
        info.append(dict(order=order,risk=risk,removed=0,maximum=m-minimum,bytes=channel_bytes,width=m))
    def offer(i):
        d=info[i];count=min(alignment,d['maximum']-d['removed'])
        if count<=0:return
        # At the final byte boundary use a smaller legal structural width.
        if remaining>0 and count*d['bytes']>remaining+tolerance_bytes:
            count=min(count,max(1,math.ceil(remaining/d['bytes'])))
        start=d['removed'];indices=d['order'][start:start+count]
        score=float(d['risk'][indices].sum())/(count*d['bytes'])
        heapq.heappush(heap,(score,i,count,start))
    for i in range(len(info)):offer(i)
    while remaining>0:
        if not heap:raise ValueError('Whole-model target infeasible under minimum MLP widths')
        _,i,count,start=heapq.heappop(heap);d=info[i]
        if start!=d['removed']:continue
        if count*d['bytes']>remaining+tolerance_bytes:
            count=min(count,max(1,math.ceil(remaining/d['bytes'])))
        d['removed']+=count;remaining-=count*d['bytes'];offer(i)
    return [sorted(d['order'][d['removed']:]) for d in info],dict(
        requested_saved_bytes=required_saving,planned_saved_bytes=sum(d['removed']*d['bytes'] for d in info),
        removed_channels=[d['removed'] for d in info],channel_bytes=[d['bytes'] for d in info])
