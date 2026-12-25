"""Original-teacher multi-position gradients and globally comparable channel scores."""
from pathlib import Path
import torch
from torch.nn import functional as F
from core.lowbit import PackedLowBitLinear
from methods.stripv15_1.deu import likelihood,decompose

def groups(guide,selection=False):
    result={}
    interval=range(guide.fit_count,len(guide.records)) if selection else range(guide.fit_count)
    for j in interval:result.setdefault(guide.sample_metadata(j)['option_group'],[]).append(j)
    return list(result.values())

def teacher_statistics(model,guide,factors,directory,emit=lambda **kw:None):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    manifest=directory/'complete.pt'
    if manifest.exists():
        saved=torch.load(manifest,weights_only=True)
        if all((directory/f'layer_{i}.pt').exists() for i in range(len(factors))):
            emit(event='reuse_v152_teacher',directory=str(directory));return saved
    device=next(model.parameters()).device;model.requires_grad_(False)
    observed=[]
    with torch.no_grad():
        for j,(ids,labels,_) in enumerate(guide.records):
            observed.append(float(likelihood(model,ids.to(device),labels.to(device))))
            if j%32==0:emit(event='teacher_likelihood',options_done=j,options_total=len(guide.records))
    fit_groups=groups(guide);coefficients={};weights={};question={}
    for q,indices in enumerate(fit_groups):
        gold=[j for j in indices if guide.records[j][2]]
        if len(gold)!=1:raise ValueError('Expected one correct option')
        other=[j for j in indices if j!=gold[0]]
        probabilities=torch.tensor([observed[j] for j in other],dtype=torch.float64).softmax(0)
        coefficients[gold[0]]=-1.
        coefficients.update({j:float(p) for j,p in zip(other,probabilities)})
        for j in indices:weights[j]=1/(len(fit_groups)*len(indices));question[j]=q
    fs=[{k:v.to(device) if torch.is_tensor(v) else v for k,v in torch.load(p,weights_only=True).items()} for p in factors]
    xs=[[] for _ in fs];grads=[[] for _ in fs]
    relevance=[torch.zeros(len(f['s']),device=device,dtype=torch.float64) for f in fs]
    state={};captured={};handles=[]
    def before_mlp(i):
        def hook(module,args):xs[i].append(args[0][0,state['positions']].detach().cpu())
        return hook
    def before_down(i):
        def hook(module,args):captured[i]=args[0][0,state['positions']].detach().float()
        return hook
    def after_down(i):
        def hook(module,args,output):
            def backward(gradient):
                g=gradient[0,state['positions']].detach().float();z=captured.pop(i);f=fs[i]
                contribution=(((z@f['v'])*f['s'])*(g@f['u'])).abs().double().mean(0)
                relevance[i].add_(contribution*weights[state['j']]);grads[i].append(g.cpu())
            output.register_hook(backward)
        return hook
    try:
        handles.append(model.model.embed_tokens.register_forward_hook(lambda m,a,o:o.requires_grad_(True)))
        for i,layer in enumerate(model.model.layers):
            handles.extend([layer.mlp.register_forward_pre_hook(before_mlp(i)),layer.mlp.down_proj.register_forward_pre_hook(before_down(i)),layer.mlp.down_proj.register_forward_hook(after_down(i))])
        for j,(ids,labels,_) in enumerate(guide.records[:guide.fit_count]):
            state.update(j=j,positions=guide.position_samples[j][0].to(device))
            with torch.enable_grad():
                loss=likelihood(model,ids.to(device),labels.to(device))*coefficients[j];loss.backward()
            if j%16==0:emit(event='teacher_eight_position_backward',options_done=j,options_total=guide.fit_count)
    finally:
        for handle in handles:handle.remove()
    for i in range(len(fs)):
        if len(xs[i])!=guide.fit_count or len(grads[i])!=guide.fit_count:raise AssertionError('Incomplete teacher capture')
        torch.save(dict(inputs=xs[i],gradients=grads[i],relevance=relevance[i].cpu()),directory/f'layer_{i}.pt')
    saved=dict(observations=observed,questions=[question[j] for j in range(guide.fit_count)],weights=[weights[j] for j in range(guide.fit_count)],fit_questions=len(fit_groups),protocol='v152_eight_positions_negative_question_margin')
    torch.save(saved,manifest);emit(event='teacher_statistics_complete',fit_questions=len(fit_groups));return saved

@torch.no_grad()
def layer_scores(mlp,guide,record,factor,teacher,bits=1):
    device=mlp.down_proj.weight.device;dtype=mlp.down_proj.weight.dtype
    d=mlp.down_proj.weight.float();dq=PackedLowBitLinear(mlp.down_proj.weight,bits).weight(dtype).float()
    qg=PackedLowBitLinear(mlp.gate_proj.weight,bits).weight(dtype)
    qu=PackedLowBitLinear(mlp.up_proj.weight,bits).weight(dtype)
    u=factor['u'].to(device);a=record['relevance'].to(device,dtype=torch.float64)
    p=(u.T@d).double();pq=(u.T@dq).double()
    spectral_d=(a[:,None]*p.square()).sum(0);spectral_q=(a[:,None]*pq.square()).sum(0);spectral_cross=(a[:,None]*p*pq).sum(0)
    norm_d=d.double().square().sum(0);norm_q=dq.double().square().sum(0);cross=(d.double()*dq.double()).sum(0)
    m=d.shape[1];task=torch.zeros(m,device=device,dtype=torch.float64);deu=torch.zeros_like(task);base=torch.zeros_like(task)
    delta_question=torch.zeros_like(task);previous=None
    for j,(x,g) in enumerate(zip(record['inputs'],record['gradients'])):
        x=x.to(device);g=g.to(device)
        z=(mlp.act_fn(mlp.gate_proj(x))*mlp.up_proj(x)).float()
        zq=(mlp.act_fn(F.linear(x,qg))*F.linear(x,qu)).float()
        question=teacher['questions'][j]
        if previous is not None and question!=previous:task.add_(delta_question.square()/teacher['fit_questions']);delta_question.zero_()
        previous=question
        _,total=guide.position_samples[j]
        delta_question.add_((z*(g@d)-zq*(g@dq)).double().sum(0)*(total/len(x)))
        z=z.double();zq=zq.double();zz=z.square().mean(0);qq=zq.square().mean(0);zqcross=(z*zq).mean(0)
        weight=teacher['weights'][j]
        deu.add_((zz*spectral_d+qq*spectral_q-2*zqcross*spectral_cross).clamp_min(0)*weight)
        base.add_((zz*norm_d+qq*norm_q-2*zqcross*cross).clamp_min(0)*weight)
    if previous is not None:task.add_(delta_question.square()/teacher['fit_questions'])
    for value in (task,deu,base):
        if not torch.isfinite(value).all():raise ValueError('Nonfinite global score')
    return dict(task=task.cpu(),deu=deu.cpu(),base=base.cpu(),relevance=record['relevance'])

@torch.no_grad()
def score_all(model,guide,factors,teacher,directory,score_directory,bits,emit=lambda **kw:None):
    directory=Path(directory);score_directory=Path(score_directory);score_directory.mkdir(parents=True,exist_ok=True)
    scores=[]
    for i,layer in enumerate(model.model.layers):
        path=score_directory/f'layer_{i}.pt'
        if path.exists():score=torch.load(path,weights_only=True)
        else:
            emit(event='global_channel_scores',layer=i,bits=bits)
            score=layer_scores(layer.mlp,guide,torch.load(directory/f'layer_{i}.pt',weights_only=True),torch.load(factors[i],weights_only=True),teacher,bits)
            torch.save(score,path)
        scores.append(score)
    denominator_task=sum(float(row['task'].sum()) for row in scores);denominator_deu=sum(float(row['deu'].sum()) for row in scores)
    if denominator_task==0 and denominator_deu==0:raise ValueError('Both score families are zero')
    for row in scores:row['score']=row['task']/max(denominator_task,1e-30)+row['deu']/max(denominator_deu,1e-30)
    normalizers=dict(task=denominator_task,deu=denominator_deu,lambda_deu=1.,zero_task=denominator_task==0,zero_deu=denominator_deu==0)
    torch.save(dict(scores=scores,normalizers=normalizers),score_directory/'global.pt')
    emit(event='global_scores_complete',**normalizers);return scores,normalizers
