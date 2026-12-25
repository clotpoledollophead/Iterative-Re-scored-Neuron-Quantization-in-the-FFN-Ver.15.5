"""Explicit token categories, contextual FFN component scores and protected IDs."""
import math
import torch
from torch.nn import functional as F

STOPWORDS=frozenset('a an the this that these those of to in on at by for from with as and or but if then is am are was were be been being do does did have has had can could would should will may might it its they them their he him his she her we us our you your i me my which what who whom whose where when how'.split())


def token_catalog(tokenizer, vocab_size, categories):
    special=set(getattr(tokenizer,'all_special_ids',[]))
    ids=list(range(vocab_size))
    if hasattr(tokenizer,'batch_decode'):
        decoded=tokenizer.batch_decode([[i] for i in ids],skip_special_tokens=False,clean_up_tokenization_spaces=False)
    else:decoded=[tokenizer.decode([i]) for i in ids]
    result=[]
    for i,text in zip(ids,decoded):
        if i in special:continue
        tags=[]
        if 'newline' in categories and ('\n' in text or '\r' in text):tags.append('newline')
        if 'colon' in categories and text.strip()==':':tags.append('colon')
        if 'stopwords' in categories and text.strip().lower() in STOPWORDS:tags.append('stopwords')
        if tags:result.append(dict(token_id=i,text=text,categories=tags))
    return result


def sample_positions(visible, formatting, limit):
    """Stratified deterministic positions and population-restoring mean weights."""
    f=visible[formatting[visible]];c=visible[~formatting[visible]]
    n=min(limit,len(visible))
    if not n:return visible[:0],torch.zeros(0,device=visible.device)
    nf=min(len(f),max(n//2,n-len(c)))
    nc=n-nf
    def choose(values,count):
        if not count:return values[:0]
        return values[torch.linspace(0,len(values)-1,count,device=values.device).round().long()]
    selected=torch.cat((choose(f,nf),choose(c,nc)))
    weights=torch.cat((torch.full((nf,),len(f)/max(1,nf)/len(visible),device=visible.device),
                       torch.full((nc,),len(c)/max(1,nc)/len(visible),device=visible.device)))
    return selected,weights


@torch.no_grad()
def collect_many(model,blocks,loader,device,format_ids,positions_per_example,max_positions):
    """Capture per-layer guide records in one pass, without changing any inputs."""
    records={name:[] for name in blocks};context={}
    captured={name:0 for name in blocks};examples={name:0 for name in blocks}
    format_tensor=torch.tensor(format_ids,dtype=torch.long,device=device)
    handles=[]
    for name,block in blocks.items():
        def hook(module,inputs,output,name=name):
            x=inputs[0]
            for b in range(len(x)):
                mask=context['attention_mask'][b].bool();ids=context['input_ids'][b]
                visible=mask.nonzero().flatten();flags=torch.isin(ids,format_tensor)
                limit=min(positions_per_example,max_positions-captured[name])
                chosen,weights=sample_positions(visible,flags,limit)
                if len(chosen):
                    records[name].append(dict(x=x[b,chosen].detach().cpu(),y=output[b,chosen].detach().cpu(),
                        format=flags[chosen].cpu(),weights=weights.cpu(),example=examples[name],
                        token_ids=ids[chosen].cpu().tolist(),positions=(chosen-(~mask).sum()).cpu().tolist(),
                        visible_positions=len(visible)))
                    captured[name]+=len(chosen)
                examples[name]+=1
        handles.append(block.register_forward_hook(hook))
    try:
        for batch in loader:
            context={k:v.to(device) for k,v in batch.items()}
            model(**context)
            if all(value>=max_positions for value in captured.values()):break
    finally:
        for handle in handles:handle.remove()
    if any(not rows for rows in records.values()):raise ValueError('No calibration positions captured for an MLP')
    return records


@torch.no_grad()
def collect(model,block,loader,device,format_ids,positions_per_example,max_positions):
    return collect_many(model,{'block':block},loader,device,format_ids,positions_per_example,max_positions)['block']


@torch.no_grad()
def static_association(embedding, basis, ids, chunk=128):
    total=torch.zeros(basis.shape[1],device=basis.device)
    if not ids:return total
    for start in range(0,len(ids),chunk):
        idx=torch.tensor(ids[start:start+chunk],device=embedding.device)
        e=F.normalize(embedding[idx].float(),dim=-1)
        total+=(e@basis).square().sum(0)
    return total/len(ids)


def choose_protected(format_score, enrichment, stability, coverage, min_enrichment, min_stability):
    eligible=(enrichment>=min_enrichment)&(stability>=min_stability)&(format_score>0)
    order=torch.argsort(format_score,descending=True,stable=True).tolist()
    total=float(format_score.sum())
    selected=[];accumulated=0.0
    if total>0:
        for i in order:
            if bool(eligible[i]):
                selected.append(i);accumulated+=float(format_score[i])
                if accumulated>=coverage*total:break
    return selected,dict(supported=total>0,requested_coverage=coverage,
        achieved_coverage=accumulated/total if total>0 else None,
        coverage_met=bool(total>0 and accumulated>=coverage*total),eligible_count=int(eligible.sum()))


@torch.no_grad()
def scores(block, up, down, records, embedding, format_ids, reference_ids, args):
    u,s,vh=up;du,ds,dvh=down
    device=u.device
    all_u=[];all_d=[];format_u=[];format_d=[];stable_u=[];stable_d=[]
    u2=u.square()
    for rec in records:
        x=rec['x'].to(device).float()
        # Keep the true gate/nonlinearity and actual component amplitudes.
        dtype=block.gate_proj.weight.dtype
        native_gate=block.act_fn(block.gate_proj(x.to(dtype)))
        z=(native_gate*block.up_proj(x.to(dtype))).float()
        g=native_gate.float()
        eu=(x@vh.T).square()*s.square()*(g.square()@u2)
        ed=(z@dvh.T).square()*ds.square()
        weights=rec['weights'].to(device)
        au=(eu*weights[:,None]).sum(0);ad=(ed*weights[:,None]).sum(0)
        all_u.append(au);all_d.append(ad)
        mask=rec['format'].to(device)
        if mask.any():
            fu=eu[mask].mean(0);fd=ed[mask].mean(0)
            format_u.append(fu);format_d.append(fd)
            stable_u.append((fu>au).float());stable_d.append((fd>ad).float())
    result={}
    for kind,basis,sv,all_rows,fmt_rows,stable_rows in (
            ('up',vh.T,s,all_u,format_u,stable_u),('down',du,ds,all_d,format_d,stable_d)):
        overall=torch.stack(all_rows).mean(0)
        fmt=torch.stack(fmt_rows).mean(0) if fmt_rows else torch.zeros_like(overall)
        stability=torch.stack(stable_rows).mean(0) if stable_rows else torch.zeros_like(overall)
        stat=static_association(embedding,basis,format_ids)
        ref=static_association(embedding,basis,reference_ids)
        enrichment=stat/ref.clamp_min(1e-30)
        protected,coverage=choose_protected(fmt,enrichment,stability,args.stripv11_format_coverage,
            args.stripv11_min_enrichment,args.stripv11_min_stability)
        protected_set=set(protected)
        remaining=[i for i in torch.argsort(overall,descending=True,stable=True).tolist() if i not in protected_set]
        result[kind]=dict(protected=protected,remaining=remaining,coverage=coverage,
            singular=sv.cpu().tolist(),context_all=overall.cpu().tolist(),context_format=fmt.cpu().tolist(),
            static_format=stat.cpu().tolist(),static_reference=ref.cpu().tolist(),
            enrichment=enrichment.cpu().tolist(),stability=stability.cpu().tolist(),
            format_examples=len(fmt_rows),calibration_examples=len(records))
    return result



@torch.no_grad()
def neuron_scores(block,up,down,component_info,records):
    """Map selected SVD components to intermediate channels, then use actual activity.

    This changes group selection only. Every channel is assigned exactly once;
    no SVD component truncation or low-rank execution is performed.
    """
    u,s,_=up;_,ds,dvh=down
    device=u.device
    uf=component_info['up']['protected'];df=component_info['down']['protected']
    up_total=(u.square()*s.square()).sum(1)
    down_total=(dvh.square()*ds.square()[:,None]).sum(0)
    up_fraction=((u[:,uf].square()*s[uf].square()).sum(1)/up_total.clamp_min(1e-30))
    down_fraction=((dvh[df].square()*ds[df].square()[:,None]).sum(0)/down_total.clamp_min(1e-30))
    association=(up_fraction+down_fraction)/2
    col_energy=block.down_proj.weight.float().square().sum(0)
    format_rows=[];all_rows=[]
    dtype=block.up_proj.weight.dtype
    for rec in records:
        x=rec['x'].to(device=device,dtype=dtype)
        z=(block.act_fn(block.gate_proj(x))*block.up_proj(x)).float()
        magnitude=z.square()*col_energy
        weights=rec['weights'].to(device)
        all_rows.append((magnitude*weights[:,None]).sum(0))
        mask=rec['format'].to(device)
        if mask.any():format_rows.append(magnitude[mask].mean(0))
    overall=torch.stack(all_rows).mean(0)
    fmt=torch.stack(format_rows).mean(0) if format_rows else torch.zeros_like(overall)
    score=association*fmt
    supported=bool(score.sum()>0)
    if not supported:
        # Explicit unsupported-category fallback; do not invent semantic evidence.
        score=overall
    order=torch.argsort(score,descending=True,stable=True).tolist()
    rows=[dict(neuron=i,svd_up_format_fraction=float(up_fraction[i]),
        svd_down_format_fraction=float(down_fraction[i]),context_format=float(fmt[i]),
        context_all=float(overall[i]),selection_score=float(score[i])) for i in range(len(score))]
    return dict(order=order,rows=rows,format_supported=supported,
        layer_allocation_priority=float((association*fmt).sum()/(fmt.sum()+overall.sum()).clamp_min(1e-30)))
