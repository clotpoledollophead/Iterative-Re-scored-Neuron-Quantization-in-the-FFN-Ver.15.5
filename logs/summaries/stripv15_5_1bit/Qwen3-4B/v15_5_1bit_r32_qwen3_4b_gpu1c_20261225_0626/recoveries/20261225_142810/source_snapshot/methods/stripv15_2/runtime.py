"""Exact global-prefix budgets and bounded cross-layer KL exchanges."""
import copy,math,time
from dataclasses import dataclass,asdict
import numpy as np
import torch
from methods.stripv15.runtime import savings_table
from methods.stripv15_1.runtime import MixedMLP151
from methods.stripv15_1.deu import likelihood
from methods.stripv14.runtime import sections
from .scoring import groups

def nonpersistent_buffers(model):
    """state_dict excludes runtime buffers such as the original FP32 RoPE frequencies."""
    result={}
    for prefix,module in model.named_modules():
        for name in module._non_persistent_buffers_set:
            value=module._buffers.get(name)
            if value is not None:result[f'{prefix}.{name}' if prefix else name]=value.detach().cpu().clone()
    return result

def restore_checkpoint(path,device='cpu'):
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
    saved=torch.load(path,map_location='cpu',weights_only=True)
    config=Qwen3Config.from_dict(saved['model_config']);config._attn_implementation='sdpa'
    model=Qwen3ForCausalLM(config).bfloat16().eval().requires_grad_(False)
    # BF16 parameter initialization must not round the native FP32 positional constants.
    # Existing V15.2 checkpoints omit these nonpersistent buffers: reconstruct them
    # from the original Qwen3 configuration, exactly as from_pretrained did.
    model.model.rotary_emb=Qwen3RotaryEmbedding(config)
    for i,layer in enumerate(model.model.layers):
        indices=saved['state_dict'].get(f'model.layers.{i}.mlp.selected_indices')
        if indices is not None and indices.numel():
            layer.mlp=MixedMLP151(layer.mlp,indices.tolist(),saved.get('group_size',64),bits=saved.get('bits',1))
    model.load_state_dict(saved['state_dict'],strict=True)
    for name,value in saved.get('nonpersistent_buffers',{}).items():
        prefix,_,key=name.rpartition('.')
        module=model.get_submodule(prefix) if prefix else model
        if key not in module._non_persistent_buffers_set:raise ValueError('Unknown runtime buffer: '+name)
        module._buffers[key]=value
    model.to(device)
    model.model.rotary_emb.original_inv_freq=model.model.rotary_emb.inv_freq
    return model

ALGORITHM='mlp_global_deu_task_int1_kl_exchange_v1'
def algorithm(bits):return f'mlp_global_deu_task_int{bits}_kl_exchange_v1'
@dataclass
class Settings:
    savings:float
    bits:int=1
    group_size:int=64
    tolerance:float=.005
    repair_rounds:int=2
    accepts_per_round:int=4
    block:int=64
    candidate_layers:int=6
    finalists:int=8
    minimum_kl_improvement:float=1e-6
    mlp_max_output_error:float=.05
    def validate(self):
        if not 0<=self.savings<1 or self.bits not in (1,2):raise ValueError('Invalid compression settings')
        if self.group_size!=64:raise ValueError('Group size must be 64')

def global_prefix(scores,tables,before,target,tolerance):
    sizes=[len(row['score']) for row in scores]
    layer=np.repeat(np.arange(len(scores)),sizes);channel=np.concatenate([np.arange(m) for m in sizes])
    combined=np.concatenate([row['score'].numpy() for row in scores]);base=np.concatenate([row['base'].numpy() for row in scores])
    order=np.lexsort((channel,layer,base,combined));li=layer[order];ch=channel[order]
    seen=np.zeros(len(scores),dtype=np.int64);delta=np.empty(len(order),dtype=np.int64)
    for j,i in enumerate(li):
        k=seen[i];delta[j]=tables[i][k+1]-tables[i][k];seen[i]+=1
    bytes_scan=np.r_[before,before+np.cumsum(delta)]
    feasible=np.flatnonzero((bytes_scan<=target)&(bytes_scan>=math.ceil(before*(1-tolerance))))
    if not len(feasible):raise ValueError('No byte-feasible global ranking prefix')
    n=int(feasible[0]);membership=[set() for _ in scores]
    for i,j in zip(li[:n],ch[:n]):membership[int(i)].add(int(j))
    return membership,dict(layer=li,channel=ch,bytes=bytes_scan,prefix_count=n,initial_bytes=int(bytes_scan[n]))

@torch.no_grad()
def choice_kl(model,guide,teacher):
    device=next(model.parameters()).device;values={}
    for indices in groups(guide,True):
        for j in indices:
            ids,labels,_=guide.records[j];values[j]=float(likelihood(model,ids.to(device),labels.to(device)))
    risks=[]
    for indices in groups(guide,True):
        original=torch.tensor([teacher['observations'][j] for j in indices],dtype=torch.float64)
        student=torch.tensor([values[j] for j in indices],dtype=torch.float64)
        tp=original.log_softmax(0);sp=student.log_softmax(0);risks.append(float((tp.exp()*(tp-sp)).sum()))
    result=sum(risks)/len(risks)
    if not math.isfinite(result):raise ValueError('Nonfinite choice KL')
    return max(0.,result)

@torch.no_grad()
def fit_inputs(model,guide,emit):
    captured=[[] for _ in model.model.layers];state={};handles=[];device=next(model.parameters()).device
    def capture(i):
        def hook(module,args):captured[i].append(args[0][0,state['positions']].detach().cpu())
        return hook
    try:
        for i,layer in enumerate(model.model.layers):handles.append(layer.mlp.register_forward_pre_hook(capture(i)))
        for j,(ids,_,_) in enumerate(guide.records[:guide.fit_count]):
            state['positions']=guide.position_samples[j][0].to(device)
            model.model(input_ids=ids.to(device),use_cache=False,return_dict=True)
            if j%64==0:emit(event='repair_current_prefix_fit',options_done=j,options_total=guide.fit_count)
    finally:
        for handle in handles:handle.remove()
    return [torch.cat(x) for x in captured]

@torch.no_grad()
def output_error(module,reference,x,device,chunk=64):
    squared=0.;energy=0.;elements=0
    for start in range(0,len(x),chunk):
        xx=x[start:start+chunk].to(device);actual=module(xx).float();expected=reference(xx).float()
        squared+=float((actual-expected).double().square().sum());energy+=float(expected.double().square().sum());elements+=expected.numel()
    return dict(mse=squared/max(elements,1),relative_error=squared/max(energy,1e-30),squared_error=squared,reference_energy=energy)

@torch.no_grad()
def compress(model,guide,factors,statistics,teacher,settings,emit=lambda **kw:None,save_layer=None):
    settings.validate();start=time.perf_counter();device=next(model.parameters()).device
    before=sections(model);b0=before['total_bytes'];reserve=min(1048576,math.floor(.001*b0))
    target=math.floor((1-settings.savings)*b0)-reserve
    # global_prefix takes the maximum permitted whole-model saving.
    upper_saving=settings.savings+settings.tolerance
    originals=[copy.deepcopy(layer.mlp).cpu() for layer in model.model.layers]
    tables=[]
    for mlp in originals:
        saved=savings_table(mlp,64,bits=settings.bits)
        original=sum(t.numel()*t.element_size() for t in mlp.state_dict().values())
        tables.append(np.asarray([original-value+4*k for k,value in enumerate(saved)],dtype=np.int64))
    fixed=b0-sum(int(t[0]) for t in tables)
    if b0-target>sum(int(t[0]-t.min()) for t in tables):raise ValueError('MLP-only storage capacity infeasible')
    memberships,scan=global_prefix(statistics,tables,b0,target,upper_saving)
    initial=[set(ids) for ids in memberships]
    initial_info=dict(prefix_count=scan['prefix_count'],initial_bytes=scan['initial_bytes'],counts=[len(ids) for ids in initial])
    orders=[np.lexsort((np.arange(len(s['score'])),s['base'].numpy(),s['score'].numpy())).tolist() for s in statistics]
    def build(i,ids):
        source=originals[i].to(device)
        try:module=MixedMLP151(source,sorted(ids),64,bits=settings.bits) if ids else copy.deepcopy(source)
        finally:source.cpu()
        return module.to(device)
    def storage(members):return fixed+sum(int(table[len(ids)]) for table,ids in zip(tables,members))
    def feasible(byte_count):return byte_count<=target and 1-byte_count/b0<=upper_saving+1e-12
    for i,ids in enumerate(memberships):
        model.model.layers[i].mlp=build(i,ids)
        emit(event='global_prefix_layer',layer=i,selected=len(ids),intermediate=len(orders[i]))
    measured=sections(model)['total_bytes']
    if measured!=storage(memberships) or not feasible(measured):raise AssertionError('Packed tensor budget disagrees with exact tables')
    if save_layer:save_layer(-1,dict(global_layer=scan['layer'],global_channel=scan['channel'],prefix_bytes=scan['bytes']),initial_info,[])
    emit(event='initial_student_kl');initial_kl=choice_kl(model,guide,teacher);current_kl=initial_kl
    emit(event='initial_student_kl_complete',kl=initial_kl,counts=initial_info['counts'])
    proposals=[];accepted=[];stop='maximum_exchanges';errors=None
    for round_index in range(settings.repair_rounds):
        for step in range(settings.accepts_per_round):
            inputs=fit_inputs(model,guide,emit);errors=[]
            for i,source in enumerate(originals):
                source.to(device)
                try:errors.append(output_error(model.model.layers[i].mlp,source,inputs[i],device))
                finally:source.cpu()
            restore_layers=sorted([i for i,ids in enumerate(memberships) if len(ids)>=settings.block],key=lambda i:(-errors[i]['mse'],i))[:settings.candidate_layers]
            next_scores={i:float(statistics[i]['score'][next(j for j in orders[i] if j not in ids)]) for i,ids in enumerate(memberships) if len(ids)<len(orders[i])}
            add_layers=sorted(next_scores,key=lambda i:(next_scores[i],i))[:settings.candidate_layers]
            screened=[];baseline_bytes=storage(memberships)
            for restore in restore_layers:
                removed=set([j for j in reversed(orders[restore]) if j in memberships[restore]][:settings.block]);restored=memberships[restore]-removed
                restore_delta=int(tables[restore][len(restored)]-tables[restore][len(memberships[restore])])
                for addition in add_layers:
                    if addition==restore:continue
                    available=[j for j in orders[addition] if j not in memberships[addition]];k=len(memberships[addition])
                    deltas=tables[addition][k+1:]-tables[addition][k]
                    estimated=int(np.argmin(np.abs(deltas+restore_delta)))+1
                    choices=range(max(1,estimated-64),min(len(available),estimated+64)+1)
                    feasible_counts=[n for n in choices if feasible(baseline_bytes+restore_delta+int(deltas[n-1]))]
                    identity=dict(round=round_index,step=step,restore_layer=restore,addition_layer=addition,restored_count=len(removed))
                    if not feasible_counts:
                        proposals.append(dict(**identity,status='budget_rejected'));continue
                    count=min(feasible_counts,key=lambda n:(abs(restore_delta+int(deltas[n-1])),n));added=memberships[addition]|set(available[:count])
                    changes={restore:build(restore,restored),addition:build(addition,added)}
                    fit_delta=0.
                    for i,module in changes.items():
                        originals[i].to(device)
                        try:fit_delta+=output_error(module,originals[i],inputs[i],device)['mse']-errors[i]['mse']
                        finally:originals[i].cpu()
                    entry=dict(**identity,added_count=count,bytes=baseline_bytes+restore_delta+int(deltas[count-1]),fit_mse_delta=fit_delta,status='fit_screened')
                    proposals.append(entry);screened.append((fit_delta,restore,addition,restored,added,entry))
                    del changes
            screened.sort(key=lambda item:(item[0],item[1],item[2]));best=None
            for item in screened[:settings.finalists]:
                fit_delta,restore,addition,restored,added,entry=item
                old={i:model.model.layers[i].mlp for i in (restore,addition)}
                try:
                    model.model.layers[restore].mlp=build(restore,restored);model.model.layers[addition].mlp=build(addition,added)
                    candidate_kl=choice_kl(model,guide,teacher)
                finally:
                    for i,module in old.items():model.model.layers[i].mlp=module
                entry.update(status='kl_evaluated',kl=candidate_kl,kl_improvement=current_kl-candidate_kl)
                emit(event='exchange_candidate',**entry)
                if current_kl-candidate_kl>settings.minimum_kl_improvement:
                    key=(candidate_kl,fit_delta,restore,addition)
                    if best is None or key<best[0]:best=(key,item)
            if best is None:
                stop='no_feasible_improving_exchange';break
            _,item=best;_,restore,addition,restored,added,entry=item
            model.model.layers[restore].mlp=build(restore,restored);model.model.layers[addition].mlp=build(addition,added)
            memberships[restore]=restored;memberships[addition]=added;current_kl=entry['kl'];entry['status']='accepted';accepted.append(dict(entry))
            emit(event='exchange_accepted',accepted_exchanges=len(accepted),**entry)
            errors=None;del inputs
        if stop=='no_feasible_improving_exchange':break
    inputs=fit_inputs(model,guide,emit);errors=[];rows=[];members=[]
    for i,ids in enumerate(memberships):
        source=originals[i].to(device)
        try:diagnostic=output_error(model.model.layers[i].mlp,source,inputs[i],device)
        finally:source.cpu()
        errors.append(diagnostic)
        row=dict(layer=i,initial_lowbit_count=len(initial[i]),lowbit_count=len(ids),bf16_count=len(orders[i])-len(ids),bits=settings.bits,
                 selected_score_mass=float(statistics[i]['score'][sorted(ids)].sum()) if ids else 0.,raw_task_mass=float(statistics[i]['task'].sum()),raw_deu_mass=float(statistics[i]['deu'].sum()),bytes=int(tables[i][len(ids)]),**diagnostic)
        rows.append(row);members.append(dict(layer=i,indices=sorted(ids),initial_indices=sorted(initial[i])))
        if save_layer:save_layer(i,statistics[i],row,sorted(ids))
    after=sections(model)
    if after['total_bytes']!=storage(memberships) or not feasible(after['total_bytes']):raise AssertionError('Final budget failure')
    final_kl=choice_kl(model,guide,teacher)
    if abs(final_kl-current_kl)>1e-7:raise AssertionError('Committed KL mismatch')
    return dict(algorithm=algorithm(settings.bits),settings=asdict(settings),before=before,after=after,
        actual_savings=1-after['total_bytes']/b0,quality_accepted=all(row['relative_error']<=settings.mlp_max_output_error for row in rows),
        layers=rows,memberships=members,initial=initial_info,initial_kl=initial_kl,final_kl=final_kl,
        repair=dict(proposals=proposals,accepted=accepted,stop_reason=stop,final_is_global_prefix=not bool(accepted),fit_screen='Actual packed MLP error on sampled inputs from the same current student prefix'),seconds=time.perf_counter()-start)
