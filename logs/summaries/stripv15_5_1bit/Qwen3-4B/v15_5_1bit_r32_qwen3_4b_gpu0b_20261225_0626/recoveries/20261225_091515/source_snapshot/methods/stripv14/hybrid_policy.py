"""Separate deletion and quantization risks; hard whole-model attention protection."""
import math
import torch
from torch.nn import functional as F
from methods.stripv11.stripv11_layers import PackedW4Linear, tensor_bytes
from .calibration import move


def protected_widths(dim,settings):
    from .progressive import widths
    minimum=math.ceil(dim*(1-settings.attention_max_prune_fraction))
    return [r for r in widths(dim,settings) if r>=minimum]


def attention_budget(before,required,mlp_caps,attention_caps,settings):
    minimum=max(0,required-sum(mlp_caps))
    # Bound attention by the necessary saving plus a small global allowance.
    headroom=settings.attention_extra_budget_fraction*before['attention_bytes']
    limit=min(sum(attention_caps),math.ceil(minimum+headroom))
    if required>sum(mlp_caps)+limit:raise ValueError('Target infeasible under protected attention bounds; choose a smaller target or explicitly relax the cap')
    return dict(required_saved_bytes=required,mlp_capacity_saved_bytes=sum(mlp_caps),
        minimum_attention_saved_bytes=minimum,maximum_attention_saved_bytes=limit,
        max_per_layer_prune_fraction=settings.attention_max_prune_fraction,
        extra_attention_budget_fraction=settings.attention_extra_budget_fraction)


def layer_budget(remaining,weights,index,mlp_caps,attention_caps,attention_left,options=None):
    def available(j,limit):
        return max([0]+[v for v in options[j] if v<=limit]) if options is not None else min(limit,attention_caps[j])
    future_attention=min(attention_left,sum(available(j,attention_left) for j in range(index+1,len(weights))))
    future=sum(mlp_caps[index+1:])+future_attention
    maximum=mlp_caps[index]+available(index,attention_left)
    desired=math.ceil(remaining*weights[index]/sum(weights[index:]))
    if remaining<=sum(mlp_caps[index:]):desired=min(desired,mlp_caps[index])
    required=max(0,remaining-future,min(maximum,desired))
    if required>maximum:raise ValueError('Remaining protected attention budget cannot meet the global target')
    reserved=max(0,remaining-required-sum(mlp_caps[index+1:]))
    return required,available(index,max(0,attention_left-reserved))


@torch.no_grad()
def quantization_order(mlp,record,group_size=64):
    """Actual channel contribution perturbation, not activation magnitude.

    Returns errors in descending order; callers select the low-error suffix.
    The error is not weighted by DEU/format association or divided by saved bytes.
    Down uses its full-matrix grouping for proposals; selected narrow Down groups
    are validated with their actual packed representation after partitioning.
    """
    device=mlp.up_proj.weight.device;dtype=mlp.up_proj.weight.dtype
    x=record['mlp_x'].to(device=device,dtype=dtype);w=record['weights'].to(device)
    qg=PackedW4Linear(mlp.gate_proj.weight,group_size).weight(dtype)
    qu=PackedW4Linear(mlp.up_proj.weight,group_size).weight(dtype)
    z=(mlp.act_fn(mlp.gate_proj(x))*mlp.up_proj(x)).float()
    zq=(mlp.act_fn(F.linear(x,qg,mlp.gate_proj.bias))*F.linear(x,qu,mlp.up_proj.bias)).float()
    d=mlp.down_proj.weight.float();dq=PackedW4Linear(mlp.down_proj.weight,group_size).weight(dtype).float()
    error=((z.square()*w[:,None]).sum(0)*d.square().sum(0)
        +(zq.square()*w[:,None]).sum(0)*dq.square().sum(0)
        -2*(z*zq*w[:,None]).sum(0)*(d*dq).sum(0)).clamp_min(0)
    return torch.argsort(error,descending=True,stable=True),error


@torch.no_grad()
def mlp_damage(candidate,record,max_positions=512):
    device=next(candidate.buffers(),None)
    if device is None:device=next(candidate.parameters())
    device=device.device
    x=record['mlp_x'];target=record['mlp_y'];w=record['weights']
    ids=torch.linspace(0,len(x)-1,min(max_positions,len(x))).long()
    y=candidate(x[ids].to(device)).float();t=target[ids].to(device).float();weights=w[ids].to(device)
    return float(((y-t).square().sum(-1)*weights).sum()/(t.square().sum(-1)*weights).sum().clamp_min(1e-30))


@torch.no_grad()
def attention_damage(layer,source,candidate,record):
    """Standalone attention output error and attention-map KL on fixed inputs."""
    device=next(source.parameters()).device;output_errors=[];kls=[]
    def scores(attn,x,kwargs):
        b,t,_=x.shape;h=attn.q_proj.out_features//attn.head_dim;kv=attn.k_proj.out_features//attn.head_dim
        q=attn.q_proj(x).view(b,t,h,attn.head_dim);k=attn.k_proj(x).view(b,t,kv,attn.head_dim)
        if hasattr(attn,'q_norm'):q=attn.q_norm(q)
        if hasattr(attn,'k_norm'):k=attn.k_norm(k)
        q=q.transpose(1,2);k=k.transpose(1,2);cos,sin=kwargs['position_embeddings']
        if hasattr(attn,'rope_indices'):cos=cos.index_select(-1,attn.rope_indices);sin=sin.index_select(-1,attn.rope_indices)
        cos=cos[:,None];sin=sin[:,None]
        def rot(a):u,v=a.chunk(2,-1);return torch.cat((-v,u),-1)
        q=q*cos+rot(q)*sin;k=k*cos+rot(k)*sin
        k=k.repeat_interleave(h//kv,1)
        value=(q.float()@k.float().transpose(-1,-2))*attn.scaling
        causal=torch.ones(t,t,device=device,dtype=torch.bool).tril()
        window=getattr(attn,'sliding_window',None)
        if window is not None:
            pos=torch.arange(t,device=device);causal&=(pos[:,None]-pos[None,:]<window)
        value=value.masked_fill(~causal,-torch.inf);mask=kwargs.get('attention_mask')
        if mask is not None:
            if mask.dtype==torch.bool:value=value.masked_fill(~mask,-torch.inf)
            else:value=value+mask
        return value.log_softmax(-1)
    for item in record['probes']:
        args=move(item['args'],device);kwargs=move(item['kwargs'],device)
        hidden=args[0] if args else kwargs['hidden_states'];x=layer.input_layernorm(hidden)
        native=candidate(hidden_states=x,attention_mask=kwargs.get('attention_mask'),
            position_embeddings=kwargs['position_embeddings'],cache_position=kwargs.get('cache_position'),past_key_values=None)
        y=native[0] if isinstance(native,tuple) else native;t=item['attention_target'].to(device).float()
        valid=item.get('visible_queries',torch.ones(hidden.shape[:2],dtype=torch.bool)).to(device).bool()
        diff=(y.float()-t).square().sum(-1);energy=t.square().sum(-1)
        output_errors.append(float(diff[valid].sum()/energy[valid].sum().clamp_min(1e-30)))
        a=scores(source,x,kwargs);b=scores(candidate,x,kwargs);p=a.exp()
        term=torch.where(p>0,p*(a-b),torch.zeros_like(p)).sum(-1)
        kls.append(float(term.permute(0,2,1)[valid].mean().clamp_min(0)))
    return dict(attention_output_error=sum(output_errors)/len(output_errors),attention_map_kl=sum(kls)/len(kls))


@torch.no_grad()
def suffix_observation(model,index,item,hidden,token_distribution=False):
    """Run the unchanged remaining decoder; compare actions in the same output space."""
    device=next(model.parameters()).device;kwargs=move(item['kwargs'],device)
    for layer in model.model.layers[index+1:]:
        args=move(item['args'],device)
        if args:value=layer(hidden,*args[1:],**kwargs)
        else:value=layer(**dict(kwargs,hidden_states=hidden))
        hidden=value[0] if isinstance(value,tuple) else value
    hidden=model.model.norm(hidden)
    labels=item.get('answer_labels')
    if labels is not None:
        labels=labels.to(device);positions=(labels[0]!=-100).nonzero().flatten();positions=positions[positions>0]
        if not len(positions):raise ValueError('No supervised GISP answer tokens for action comparison')
        if token_distribution:
            return model.lm_head(hidden[:,positions[-1]-1]).float().log_softmax(-1)[0].cpu()
        logits=model.lm_head(hidden[:,positions-1]);logp=logits.float().log_softmax(-1)
        return logp.gather(-1,labels[:,positions,None]).sum().cpu()
    valid=item.get('visible_queries',torch.ones(hidden.shape[:2],dtype=torch.bool))
    pos=int(valid[0].nonzero().flatten()[-1])
    return model.lm_head(hidden[:,pos]).float().log_softmax(-1)[0].cpu()


@torch.no_grad()
def semantic_reference(model,index,record,teacher=None):
    groups={};counts={}
    for item in record['probes']:
        if item.get('option_group') is not None:
            groups.setdefault(item['option_group'],set()).add(item['option_index']);counts[item['option_group']]=item.get('option_count',4)
    choice=bool(groups) and all(v==set(range(counts[k])) for k,v in groups.items())
    observations=[suffix_observation(model,index,item,item['target'].to(next(model.parameters()).device),not choice) for item in record['probes']]
    reference=dict(choice=choice,observations=observations,baseline_teacher_response_kl=0.,teacher_scope='current uncompressed block and suffix')
    if teacher is not None:
        if teacher['choice']!=choice or len(teacher['observations'])!=len(observations):raise ValueError('Original teacher/probe ordering changed')
        reference.update(observations=teacher['observations'],teacher_scope='original complete BF16 model')
        reference['baseline_teacher_response_kl']=response_risk(record,reference,observations)['teacher_response_kl']
    return reference


@torch.no_grad()
def semantic_damage(model,index,record,reference):
    device=next(model.parameters()).device;observations=[]
    for item in record['probes']:
        value=model.model.layers[index](*move(item['args'],device),**move(item['kwargs'],device))
        hidden=value[0] if isinstance(value,tuple) else value
        observations.append(suffix_observation(model,index,item,hidden,not reference['choice']))
    risk=response_risk(record,reference,observations)
    risk['teacher_response_kl_increase']=risk['teacher_response_kl']-reference.get('baseline_teacher_response_kl',0.)
    risk['teacher_reference_scope']=reference.get('teacher_scope','current uncompressed block and suffix')
    return risk


def response_risk(record,reference,observations):
    if not reference['choice']:
        values=[float((a.exp()*(a-b)).sum().clamp_min(0)) for a,b in zip(reference['observations'],observations)]
        return dict(teacher_response_kl=sum(values)/len(values),semantic_metric='suffix next-token distribution KL')
    groups={}
    for i,item in enumerate(record['probes']):groups.setdefault(item['option_group'],[]).append(i)
    losses=[];drops=[]
    for indices in groups.values():
        indices=sorted(indices,key=lambda i:record['probes'][i]['option_index'])
        a=torch.stack([reference['observations'][i] for i in indices]).log_softmax(0)
        b=torch.stack([observations[i] for i in indices]).log_softmax(0)
        losses.append(float((a.exp()*(a-b)).sum().clamp_min(0)))
        gold=next((j for j,i in enumerate(indices) if record['probes'][i].get('is_positive')),None)
        if gold is not None:
            other=[j for j in range(len(indices)) if j!=gold]
            drops.append(max(0.,float((a[gold]-a[other].max())-(b[gold]-b[other].max()))))
    return dict(teacher_response_kl=sum(losses)/len(losses),semantic_metric='suffix multiple-choice posterior KL',
        teacher_correct_margin_drop=sum(drops)/len(drops) if drops else None)


def action_key(detail,block_error):
    """Storage is a feasibility constraint; never a ranking weight or divisor."""
    return (detail['teacher_response_kl_increase'],detail.get('teacher_correct_margin_drop') or 0.,block_error)
