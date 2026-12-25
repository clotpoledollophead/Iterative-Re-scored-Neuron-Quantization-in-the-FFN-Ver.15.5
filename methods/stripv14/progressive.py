"""Progressive joint block reconstruction: independent QK, VO and MLP budgets."""
import math,time
from dataclasses import asdict
import torch
from methods.stripv11.stripv11_layers import tensor_bytes
from .allocation import compile_attention,geometry,width_for
from .calibration import capture,probe_error,move
from .layers import frozen_linear


def widths(dim,settings):
    low=width_for(0,dim,settings.head_alignment,settings.min_head_dim)
    return sorted(set([dim,low]+list(range(low,dim,settings.head_alignment))),reverse=True)


def full_specs(attn,index):
    dim,nq,nkv=geometry(attn)
    return [dict(layer=index,projection=p,head=h,rank=dim,keep=list(range(dim)))
            for p,n in [('q',nq),('k',nkv),('v',nkv),('o',nq)] for h in range(n)]


def channel_bytes(mlp):
    return sum(p.weight.element_size()*(p.out_features if n=='down_proj' else p.in_features)
        +(p.bias.element_size() if p.bias is not None and n!='down_proj' else 0)
        for n,p in [('gate_proj',mlp.gate_proj),('up_proj',mlp.up_proj),('down_proj',mlp.down_proj)])


def channel_order(mlp,record):
    # Activation times its output vector: the same output-reconstruction principle as attention.
    energy=(record['z'].float().square()*record['weights'][:,None]).sum(0)
    energy*=mlp.down_proj.weight.detach().float().square().sum(0).cpu()
    return torch.argsort(energy,descending=True,stable=True),energy


@torch.no_grad()
def fit_attention_output(layer,record,ridge,max_positions):
    """Residual ridge correction to O on fit probes; selection uses separate probes."""
    xs=[];ys=[];current=[];device=next(layer.parameters()).device
    handle=layer.self_attn.o_proj.register_forward_pre_hook(lambda m,a:current.append(a[0].detach()))
    try:
        fit=record.get('fit_probes',record['probes'][:max(1,len(record['probes'])//2)])
        for probe in fit:
            current.clear()
            layer(*move(probe['args'],device),**move(probe['kwargs'],device))
            x=current[0].reshape(-1,current[0].shape[-1]).float()
            y=probe['attention_target'].to(device).reshape(-1,layer.self_attn.o_proj.out_features).float()
            n=min(len(x),max(1,max_positions//len(fit)))
            ids=torch.linspace(0,len(x)-1,n,device=device).long();xs.append(x[ids]);ys.append(y[ids])
    finally:handle.remove()
    x=torch.cat(xs);target=torch.cat(ys);o=layer.self_attn.o_proj
    residual=target-x@o.weight.float().T
    if o.bias is not None:residual-=o.bias.float()
    gram=x@x.T;lam=ridge*gram.diag().mean().clamp_min(1e-12)
    delta=x.T@torch.linalg.solve(gram+lam*torch.eye(len(x),device=device),residual)
    if not torch.isfinite(delta).all():raise ValueError('Nonfinite O residual fit')
    o.weight.copy_((o.weight.float()+delta.T).to(o.weight.dtype))


@torch.no_grad()
def fit_block_down(layer,record,ridge,max_positions):
    """Fit the MLP Down correction to the teacher block, after candidate attention."""
    xs=[];ys=[];values={};device=next(layer.parameters()).device
    handles=[layer.mlp.down_proj.register_forward_pre_hook(lambda m,a:values.update(z=a[0].detach())),
        layer.post_attention_layernorm.register_forward_pre_hook(lambda m,a:values.update(u=a[0].detach()))]
    try:
        fit=record.get('fit_probes',record['probes'][:max(1,len(record['probes'])//2)])
        for probe in fit:
            layer(*move(probe['args'],device),**move(probe['kwargs'],device))
            x=values['z'].reshape(-1,values['z'].shape[-1]).float()
            target=(probe['target'].to(device).float()-values['u'].float()).reshape(-1,layer.mlp.down_proj.out_features)
            n=min(len(x),max(1,max_positions//len(fit)))
            ids=torch.linspace(0,len(x)-1,n,device=device).long();xs.append(x[ids]);ys.append(target[ids])
    finally:
        for handle in handles:handle.remove()
    x=torch.cat(xs);target=torch.cat(ys);down=layer.mlp.down_proj
    residual=target-x@down.weight.float().T
    if down.bias is not None:residual-=down.bias.float()
    gram=x@x.T;lam=ridge*gram.diag().mean().clamp_min(1e-12)
    delta=x.T@torch.linalg.solve(gram+lam*torch.eye(len(x),device=device),residual)
    if not torch.isfinite(delta).all():raise ValueError('Nonfinite joint Down correction')
    down.weight.copy_((down.weight.float()+delta.T).to(down.weight.dtype))


@torch.no_grad()
def compress_joint(model,guide,settings,*,tokenizer=None,progress=None):
    from .runtime import sections,shrink_mlp
    start=time.perf_counter();model.eval().requires_grad_(False);layers=model.model.layers
    before=sections(model);target=math.floor((1-settings.savings)*before['total_bytes'])
    def emit(event,**fields):
        if progress:progress(dict(event=event,algorithm='joint_progressive_block_reconstruction_v2',**fields))
    if settings.savings==0:
        return dict(version='stripv14',algorithm='joint_progressive_block_reconstruction_v2',settings=asdict(settings),
            before=before,after_attention=before,after=before,requested_savings=0.,actual_savings=0.,
            target_bytes=target,budget_met=True,layers=[],source_deus=dict(original=0,removed=0,by_projection={}),
            quality_accepted=True,compression_seconds=time.perf_counter()-start)
    if target<=before['fixed_bytes']:raise ValueError('Target exceeds the editable-weight feasibility bound')
    emit('capture_allocation_guide')
    initial=capture(model,guide,tokenizer,max_positions=settings.max_positions,probes=settings.probe_examples)
    capacities=[];weights=[];editable=[]
    for i,l in enumerate(layers):
        dim,nq,nkv=geometry(l.self_attn);low=min(widths(dim,settings));d=l.self_attn.q_proj.in_features
        attention_saving=2*d*(nq+nkv)*(dim-low)*l.self_attn.q_proj.weight.element_size()
        m=l.mlp.up_proj.out_features;minimum=max(1,math.ceil(settings.min_mlp_fraction*m))
        capacity=attention_saving+(m-minimum)*channel_bytes(l.mlp)
        capacities.append(capacity);size=tensor_bytes(l.self_attn)+tensor_bytes(l.mlp);editable.append(size)
        _,energy=channel_order(l.mlp,initial[i]);n=max(1,int(.3*m))
        block_energy=sum(float(p['target'].float().square().mean()) for p in initial[i]['probes'])/max(1,len(initial[i]['probes']))
        sensitivity=float(energy.sort().values[:n].sum())/(block_energy*l.mlp.down_proj.out_features+1e-30)
        weights.append(max(1e-12,sensitivity))
    if before['total_bytes']-target>sum(capacities):raise ValueError('Whole-model target infeasible under minimum structural widths')
    median=sorted(weights)[len(weights)//2]
    weights=[size*max(.5,min(2.,math.sqrt(median/value))) for size,value in zip(editable,weights)]
    del initial
    metadata=[];deus={p:dict(original=0,removed=0) for p in 'qkvo'};mlp_removed=[]
    for i,layer in enumerate(layers):
        # Both sublayers are original here; all upstream layers are already compressed.
        emit('capture_progressive_layer',layer=i)
        record=capture(model,guide,tokenizer,indices=[i],max_positions=settings.max_positions,probes=settings.probe_examples)[i]
        validation=dict(record)
        if len(record['probes'])>=2:validation['probes']=record['probes'][max(1,len(record['probes'])//2):]
        attn,mlp=layer.self_attn,layer.mlp;original_bytes=tensor_bytes(attn)+tensor_bytes(mlp)
        remaining=max(0,tensor_bytes(model)-target)
        wanted=min(capacities[i],remaining*weights[i]/sum(weights[i:]))
        wanted=max(wanted,remaining-sum(capacities[i+1:]));wanted=max(0,math.ceil(wanted))
        limit=original_bytes-wanted;dim,nq,nkv=geometry(attn);order,energy=channel_order(mlp,record)
        m=mlp.up_proj.out_features;minimum=max(1,math.ceil(m*settings.min_mlp_fraction));cb=channel_bytes(mlp)
        specs=full_specs(attn,i);cache={};best=[];candidate_log=[]
        baseline_error=probe_error(layer,validation)
        def assess(a,detail,keep,refit=False,fit_o=False):
            layer.self_attn=a;layer.mlp=shrink_mlp(mlp,keep,record,refit=False,ridge=settings.ridge) if len(keep)<m else mlp
            if fit_o:fit_attention_output(layer,record,settings.ridge,settings.max_positions)
            if refit and len(keep)<m:fit_block_down(layer,record,settings.ridge,settings.max_positions)
            error=probe_error(layer,validation);size=tensor_bytes(layer.self_attn)+tensor_bytes(layer.mlp)
            if error is None or not math.isfinite(error):return None
            if size>limit or limit-size>=cb:return None
            return (error,a,layer.mlp,dict(detail),keep,refit,fit_o,size)
        try:
            for rq in widths(dim,settings):
                for rv in widths(dim,settings):
                    if settings.couple_score_value and rq!=rv:continue
                    # Actual tensor size includes Q/K norms, biases and RoPE maps.
                    a,detail=compile_attention(attn,record,specs,alignment=settings.head_alignment,
                        min_dim=settings.min_head_dim,couple=False,temperature=settings.temperature,
                        score_dim=rq,value_dim=rv,decomposition_cache=cache)
                    a.require_fused=settings.require_fused
                    need=max(0,tensor_bytes(a)+tensor_bytes(mlp)-limit)
                    remove=math.ceil(need/cb)
                    if remove>m-minimum:continue
                    # Never remove extra MLP channels just to reach a coarse alignment.
                    keep=sorted(order[:m-remove].tolist())
                    row=assess(a,detail,keep)
                    if row is None:continue
                    candidate_log.append(dict(score_dim=rq,value_dim=rv,mlp_width=len(keep),
                        saved_bytes=original_bytes-row[-1],block_error=row[0]))
                    best.append(row);best.sort(key=lambda r:r[0]);best=best[:3]
                    emit('joint_candidate',layer=i,**candidate_log[-1])
                    layer.self_attn,layer.mlp=attn,mlp
            if not best:raise ValueError(f'No feasible joint candidate at layer {i}, requested saved bytes {wanted}')
            # Refits are optional candidates, selected against separate validation probes.
            options=list(best)
            for row in best:
                import copy
                for refit,fit_o in ((True,False),(False,True),(True,True)):
                    if refit and not settings.refit_down:continue
                    # Preserve each original candidate while fitting correction weights.
                    a=copy.deepcopy(row[1])
                    candidate=assess(a,row[3],row[4],refit=refit,fit_o=fit_o)
                    if candidate is not None:options.append(candidate)
            chosen=min(options,key=lambda r:r[0]);error,a,reduced,detail,keep,refit,fit_o,size=chosen
            layer.self_attn,layer.mlp=a,reduced
        except BaseException:
            layer.self_attn,layer.mlp=attn,mlp
            raise
        detail.update(mlp_original_width=m,mlp_width=len(keep),retained_mlp_channels=keep,
            mlp_refit=refit,attention_output_refit=fit_o,progressive=True,
            allocation_saved_bytes=original_bytes-size,allocation_requested_bytes=wanted,
            block_probe_relative_squared_error=error,uncompressed_block_probe_error=baseline_error,
            local_quality_accepted=error<=settings.block_error_threshold,
            mlp_local_quality_accepted=error<=settings.block_error_threshold,
            joint_candidates=candidate_log,joint_candidate_count=len(candidate_log),best_unrefitted_block_error=min(c['block_error'] for c in candidate_log),validation_probe_examples=len(validation['probes']),
            joint_refinement=True)
        for p,n,r in [('q',nq,a.head_dim),('k',nkv,a.head_dim),('v',nkv,a.value_dim),('o',nq,a.value_dim)]:
            deus[p]['original']+=n*dim;deus[p]['removed']+=n*(dim-r)
        metadata.append(detail);mlp_removed.append(m-len(keep))
        emit('commit_joint_layer',layer=i,score_dim=a.head_dim,value_dim=a.value_dim,mlp_width=len(keep),
            block_error=error,saved_bytes=original_bytes-size)
        del cache,record,validation,best,options,attn,mlp
    after=sections(model);actual=1-after['total_bytes']/before['total_bytes']
    if after['total_bytes']>target:raise AssertionError('Measured model exceeds target byte budget')
    if actual>settings.savings+settings.tolerance+1e-12:raise ValueError(f'Budget overshoot: {actual} vs {settings.savings}')
    original=sum(d['original'] for d in deus.values());removed=sum(d['removed'] for d in deus.values())
    return dict(version='stripv14',algorithm='joint_progressive_block_reconstruction_v2',settings=asdict(settings),
        before=before,after_attention=dict(after,mlp_bytes=before['mlp_bytes'],total_bytes=after['total_bytes']+before['mlp_bytes']-after['mlp_bytes']),after=after,
        requested_savings=settings.savings,actual_savings=actual,target_bytes=target,budget_met=True,
        source_deus=dict(original=original,removed=removed,actual_fraction=removed/original,by_projection=deus,
            definition='Removed executable per-head dimensions; no extra source-SVD truncation quota'),
        layers=metadata,source_deu_masks=[],mlp_plan=dict(removed_channels=mlp_removed),
        source_scoring='Joint block-output reconstruction at matched bytes; independent QK/VO and MLP',
        quality_accepted=all(r['local_quality_accepted'] for r in metadata),
        quality_scope='Separate fit/selection guide probes where available; official datasets never select candidates',
        compression_seconds=time.perf_counter()-start)
