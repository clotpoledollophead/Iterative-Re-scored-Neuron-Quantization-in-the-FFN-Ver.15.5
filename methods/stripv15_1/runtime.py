"""Progressive DEU proposals with held-out original-teacher KL selection."""
import math,time
from dataclasses import dataclass,asdict
import torch
from methods.stripv15.runtime import MixedMLP,Settings as V15Settings,savings_table,candidate_counts
from methods.stripv11.stripv11_layers import tensor_bytes
from methods.stripv14.calibration import move,probe_error
from methods.stripv14.hybrid_policy import semantic_reference,semantic_damage,action_key,mlp_damage
from methods.stripv14.runtime import sections
from .data import positions
from .deu import channel_scores

ALGORITHM='mlp_channel_int2_deu_dataset_kl_v1'

def algorithm(bits):return f'mlp_channel_int{bits}_deu_dataset_kl_v1'

@dataclass
class Settings(V15Settings):
    deu_lambda:float=1.
    margin_mu:float=1.
    bits:int=2

    def validate(self):
        super().validate()
        if self.bits not in (1,2):raise ValueError('Expected 1-bit or 2-bit weights')

class MixedMLP151(MixedMLP):
    def __init__(self,source,indices,group_size=64,bits=2):
        super().__init__(source,indices,group_size,bits=bits)
        self.register_buffer('selected_indices',torch.tensor(sorted(indices),dtype=torch.int32,device=source.up_proj.weight.device))

class _StopCapture(Exception):pass

def restore_checkpoint(path,device='cpu'):
    from transformers import Qwen3Config,Qwen3ForCausalLM
    saved=torch.load(path,map_location='cpu',weights_only=True)
    config=Qwen3Config.from_dict(saved['model_config'])
    config._attn_implementation='sdpa'
    model=Qwen3ForCausalLM(config).bfloat16().eval().requires_grad_(False)
    memberships=saved.get('memberships')
    if memberships is None:
        memberships=[dict(layer=i,indices=saved['state_dict'].get(
            f'model.layers.{i}.mlp.selected_indices',torch.empty(0,dtype=torch.int32)).tolist())
            for i in range(config.num_hidden_layers)]
    for row in memberships:
        if row['indices']:
            layer=model.model.layers[row['layer']]
            layer.mlp=MixedMLP151(layer.mlp,row['indices'],saved.get('group_size',64),bits=saved.get('bits',2))
    model.load_state_dict(saved['state_dict'],strict=True)
    return model.to(device)

@torch.no_grad()
def capture_layer(model,guide,index,emit=lambda **kw:None):
    layer=model.model.layers[index];device=next(model.parameters()).device
    record=dict(mlp_x=[],mlp_y=[],probes=[]);current={};handles=[]
    initial=guide.cache_layer is None
    fit_probe_groups=set(guide.fit_groups[:2])
    def before_mlp(module,args):
        if current['example']<guide.fit_count:record['mlp_x'].append(args[0][0,current['pos']].cpu())
    def after_mlp(module,args,output):
        if current['example']<guide.fit_count:record['mlp_y'].append(output[0,current['pos']].cpu())
    def before(module,args,kwargs):
        j=current['example'];meta=guide.sample_metadata(j)
        if j>=guide.fit_count or meta['option_group'] in fit_probe_groups:
            current['probe']=dict(args=move(args,'cpu'),kwargs=move({k:v for k,v in kwargs.items() if k!='past_key_values'},'cpu'),
                answer_labels=guide.records[j][1],**meta)
    def after(module,args,output):
        if 'probe' in current:
            p=current.pop('probe');p['target']=move(output[0] if isinstance(output,tuple) else output,'cpu');record['probes'].append(p)
        if initial:raise _StopCapture()
    try:
        if initial:handles.append(layer.register_forward_pre_hook(guide.cache_first,with_kwargs=True))
        handles.extend([layer.mlp.register_forward_pre_hook(before_mlp),layer.mlp.register_forward_hook(after_mlp),
            layer.register_forward_pre_hook(before,with_kwargs=True),layer.register_forward_hook(after)])
        for j,(ids,labels,_) in enumerate(guide.records):
            current.update(example=j,pos=positions(labels,j).to(device))
            if initial:
                try:model.model(input_ids=ids.to(device),use_cache=False,return_dict=True)
                except _StopCapture:pass
            else:guide.run_cached(model,index,j)
            if j%128==0:emit(event='capture_fit_and_selection',layer=index,options_done=j,options_total=len(guide))
    finally:
        for h in handles:h.remove()
    if initial:guide.cache_layer=index
    record['mlp_x']=torch.cat(record['mlp_x']);record['mlp_y']=torch.cat(record['mlp_y'])
    record['weights']=torch.full((len(record['mlp_x']),),1/len(record['mlp_x']))
    fit=dict(record,probes=[p for p in record['probes'] if p['option_group'] in fit_probe_groups])
    selection=dict(probes=[p for p in record['probes'] if p['option_group'] in guide.selection_groups])
    if not fit['probes'] or not selection['probes']:raise ValueError('Missing disjoint probes')
    return record,fit,selection

@torch.no_grad()
def compress(model,guide,factors,statistics,teacher,settings,emit=lambda **kw:None,save_layer=None):
    settings.validate();start=time.perf_counter()
    if model.config.model_type!='qwen3':raise ValueError('Qwen3 required')
    if any(p.dtype!=torch.bfloat16 for p in model.parameters()):raise ValueError('Fresh BF16 model required')
    before=sections(model)
    # Reserve a small portion of the allowed tolerance for checkpoint headers.
    metadata_reserve=min(1048576,math.floor(.001*before['total_bytes']))
    target=math.floor((1-settings.savings)*before['total_bytes'])-metadata_reserve
    tolerance=max(0,math.floor(settings.tolerance*before['total_bytes'])-metadata_reserve);layers=model.model.layers
    tables=[[s-4*k for k,s in enumerate(savings_table(l.mlp,settings.group_size,bits=settings.bits))] for l in layers]
    caps=[max(t) for t in tables]
    if before['total_bytes']-target>sum(caps):raise ValueError(f'MLP-only INT{settings.bits} target infeasible')
    guide.reset_cache();rows=[];memberships=[]
    allocation=[tensor_bytes(l.mlp) for l in layers]
    for i,layer in enumerate(layers):
        emit(event='layer_start',layer=i,total_layers=len(layers))
        record,fit,selection=capture_layer(model,guide,i,emit)
        factor=torch.load(factors[i],weights_only=True)
        order,diagnostic=channel_scores(layer.mlp,record,factor,statistics[i],settings.deu_lambda,settings.margin_mu,bits=settings.bits)
        source=layer.mlp;remaining=max(0,tensor_bytes(model)-target)
        required=max(0,remaining-sum(caps[i+1:]))
        desired=max(required,min(caps[i],math.ceil(remaining*allocation[i]/sum(allocation[i:]))))
        minimum=max(required,desired-max(1,tolerance//len(layers)))
        counts=candidate_counts(tables[i],desired,minimum,remaining,tolerance)
        reference=semantic_reference(model,i,selection,teacher=teacher)
        outcomes=[]
        for count in counts:
            chosen=order[:count].tolist();candidate=MixedMLP151(source,chosen,settings.group_size,bits=settings.bits) if count else source
            if tensor_bytes(source)-tensor_bytes(candidate)!=tables[i][count]:raise AssertionError('Byte table mismatch')
            layer.mlp=candidate
            try:
                local=probe_error(layer,fit);block=probe_error(layer,selection)
                risk=semantic_damage(model,i,selection,reference);error=mlp_damage(candidate,record)
            finally:layer.mlp=source
            detail=dict(layer=i,**{f'int{settings.bits}_channels':count},mlp_output_error=error,quality_accepted=error<=settings.mlp_max_output_error,
                pilot_error=local,block_error=block,mlp_saved_bytes=tables[i][count],**risk)
            outcomes.append((action_key(detail,block),chosen,detail))
            del candidate
            emit(event='candidate',**detail)
        _,chosen,detail=min(outcomes,key=lambda r:r[0])
        layer.mlp=MixedMLP151(source,chosen,settings.group_size,bits=settings.bits) if chosen else source
        detail.update(candidates=[o[2].copy() for o in outcomes],original_channels=source.up_proj.out_features,
            **{f'int{settings.bits}_fraction':len(chosen)/source.up_proj.out_features},actual_model_bytes=tensor_bytes(model),
            svd_relative_residual=factor['relative_residual'],deu_zero_fallback=statistics[i]['zero_relevance'])
        rows.append(detail);memberships.append(dict(layer=i,indices=chosen))
        if save_layer:save_layer(i,diagnostic,detail,chosen)
        del source,record,fit,selection,diagnostic
        emit(event='commit_layer',layer=i,**{f'int{settings.bits}_channels':len(chosen)},actual_model_bytes=detail['actual_model_bytes'])
        guide.advance(model,i)
    guide.reset_cache();after=sections(model);actual=1-after['total_bytes']/before['total_bytes']
    if after['total_bytes']>target or actual>settings.savings+settings.tolerance:
        raise ValueError(f"Final byte target mismatch: before={before['total_bytes']}, after={after['total_bytes']}, target={target}, actual_saving={actual}")
    return dict(version='stripv15.1',algorithm=algorithm(settings.bits),bits=settings.bits,settings=asdict(settings),before=before,after=after,
        actual_savings=actual,requested_savings=settings.savings,budget_met=True,attention_saved_bytes=0,
        quality_accepted=all(r['quality_accepted'] for r in rows),layers=rows,memberships=memberships,
        metadata_reserve_bytes=metadata_reserve,compression_seconds=time.perf_counter()-start)
