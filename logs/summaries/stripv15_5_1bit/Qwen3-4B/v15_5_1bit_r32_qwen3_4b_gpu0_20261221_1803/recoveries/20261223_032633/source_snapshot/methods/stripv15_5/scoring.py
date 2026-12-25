"""Every call measures the current student's likelihoods, inputs and gradients."""
import hashlib
import torch
from methods.stripv15_1.deu import likelihood,decompose
from methods.stripv15_2.scoring import groups
from methods.stripv15_1.deu import channel_scores
from .autograd import packed_input_gradients

@torch.no_grad()
def original_targets(model,guide,emit=lambda **kw:None):
    device=next(model.parameters()).device;observed=[]
    for j,(ids,labels,_) in enumerate(guide.records):
        observed.append(float(likelihood(model,ids.to(device),labels.to(device))))
        if j%64==0:emit(event='original_teacher_choice_targets',options_done=j,options_total=len(guide.records))
    return dict(observations=observed,scope='fixed_original_bf16_teacher')

def current_statistics(model,guide,factors,emit=lambda **kw:None):
    """No teacher-gradient cache: fresh two-pass whole-student measurement."""
    device=next(model.parameters()).device;model.requires_grad_(False);observed=[]
    with torch.no_grad():
        for j,(ids,labels,_) in enumerate(guide.records[:guide.fit_count]):
            observed.append(float(likelihood(model,ids.to(device),labels.to(device))))
            if j%64==0:emit(event='current_student_likelihood',options_done=j,options_total=guide.fit_count)
    coefficients={};weights={};questions={};losses=[];fit_groups=groups(guide)
    for q,indices in enumerate(fit_groups):
        gold=[j for j in indices if guide.records[j][2]]
        if len(gold)!=1:raise ValueError('One gold option required')
        alternatives=[j for j in indices if j!=gold[0]]
        values=torch.tensor([observed[j] for j in alternatives],dtype=torch.float32)
        coefficients[gold[0]]=1.
        coefficients.update({j:-float(p) for j,p in zip(alternatives,values.softmax(0))})
        losses.append(float(observed[gold[0]]-values.logsumexp(0)))
        for j in indices:weights[j]=1/guide.fit_count;questions[j]=q
    factors_gpu=[{k:v.to(device) for k,v in torch.load(path,weights_only=True).items() if k in ('u','s','v')} for path in factors]
    bases=[f['u'] for f in factors_gpu]
    inputs=[[] for _ in bases];gradients=[[] for _ in bases]
    relevance=[torch.zeros(u.shape[1],device=device,dtype=torch.float32) for u in bases]
    state={};gated={};handles=[]
    def before(i):
        def hook(module,args):inputs[i].append(args[0][0,state['positions']].detach().cpu())
        return hook
    def after(i):
        def hook(module,args,output):
            if not output.requires_grad:raise RuntimeError('Current MLP activation gradient is disconnected')
            def backward(gradient):
                g=gradient[0,state['positions']].detach().float();z=gated.pop(i);f=factors_gpu[i]
                relevance[i].add_((((z@f['v'])*f['s'])*(g@f['u'])).abs().sum(0))
                gradients[i].append(g.cpu())
            output.register_hook(backward)
        return hook
    def capture_gated(i,indices,width):
        def hook(module,args):
            z=args[0][0,state['positions']].detach().float()
            if indices is None:gated[i]=z
            else:
                if i not in gated:gated[i]=torch.empty((len(state['positions']),width),device=device,dtype=torch.float32)
                gated[i][:,indices]=z
        return hook
    try:
        handles.append(model.model.embed_tokens.register_forward_hook(lambda m,a,o:o.requires_grad_(True)))
        for i,layer in enumerate(model.model.layers):
            mlp=layer.mlp
            handles.extend([mlp.register_forward_pre_hook(before(i)),mlp.register_forward_hook(after(i))])
            if hasattr(mlp,'down_proj'):
                handles.append(mlp.down_proj.register_forward_pre_hook(capture_gated(i,None,mlp.up_proj.out_features)))
            else:
                selected=mlp.selected_indices.long();width=mlp.intermediate_size
                available=torch.ones(width,device=device,dtype=torch.bool);available[selected]=False;high=available.nonzero().flatten()
                if mlp.bf16_down is not None:handles.append(mlp.bf16_down.register_forward_pre_hook(capture_gated(i,high,width)))
                if mlp.int2_down is not None:handles.append(mlp.int2_down.register_forward_pre_hook(capture_gated(i,selected,width)))
        with packed_input_gradients(model):
            for j,(ids,labels,_) in enumerate(guide.records[:guide.fit_count]):
                state.update(j=j,positions=guide.position_samples[j][0].to(device))
                with torch.enable_grad():
                    loss=likelihood(model,ids.to(device),labels.to(device))*coefficients[j];loss.backward()
                if j%16==0:emit(event='current_student_margin_backward',options_done=j,options_total=guide.fit_count)
    finally:
        for handle in handles:handle.remove()
    records=[];fingerprints=[]
    for i in range(len(bases)):
        if len(inputs[i])!=guide.fit_count or len(gradients[i])!=guide.fit_count:raise AssertionError('Incomplete current-state capture')
        digest=hashlib.sha256()
        for value in gradients[i]:digest.update(value.contiguous().numpy().tobytes())
        fingerprints.append(digest.hexdigest())
        records.append(dict(inputs=inputs[i],gradients=gradients[i],relevance=relevance[i].cpu()/guide.fit_count))
    return records,dict(observations=observed,questions=[questions[j] for j in range(guide.fit_count)],weights=[weights[j] for j in range(guide.fit_count)],
        coefficients=[coefficients[j] for j in range(guide.fit_count)],fit_questions=len(fit_groups),mean_gold_margin=sum(losses)/len(losses),gradient_sha256=fingerprints,
        protocol='fresh_current_student_v151_margin_deu_v1')

@torch.no_grad()
def rescore(model,originals,guide,factors,memberships,emit=lambda **kw:None,bits=1):
    with torch.enable_grad():statistics,metadata=current_statistics(model,guide,factors,emit)
    device=next(model.parameters()).device;scores=[]
    for i,source in enumerate(originals):
        source.to(device)
        try:
            record=statistics[i]
            _,diagnostics=channel_scores(source,dict(mlp_x=torch.cat(record['inputs'])),torch.load(factors[i],weights_only=True),
                dict(gradients=torch.cat(record['gradients']),relevance=record['relevance']),bits=bits)
            diagnostics['relevance']=record['relevance'].clone()
            scores.append(diagnostics)
        finally:source.cpu()
        statistics[i].clear()
        emit(event='current_state_channel_scores',layer=i,layers_total=len(originals))
    metadata['normalization']=dict(method='unchanged_v151_channel_score',deu_lambda=1.,margin_mu=1.,selection='within_each_layer_only')
    return scores,metadata
