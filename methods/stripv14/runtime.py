"""V14 global source-DEU selection, progressive compilation, and measured budget closure."""
from dataclasses import dataclass,asdict
import math,time,copy
import torch
from methods.stripv11.stripv11_layers import tensor_bytes
from .allocation import deu_specs,select_deus,compile_attention,plan_mlp
from .calibration import capture,probe_error
from .layers import ReducedMLP,frozen_linear


@dataclass
class CompressionSettings:
    savings: float=.2
    tolerance: float=.005
    min_head_dim: int=32
    head_alignment: int=16
    min_deu_rank: int=16
    couple_score_value: bool=False
    joint_progressive: bool=True
    mixed_precision: bool=False
    hybrid_precision: bool=False
    hybrid_attention_policy: str="protected"
    deu_high_energy_coverage: float=.8
    attention_max_prune_fraction: float=.25
    attention_extra_budget_fraction: float=.02
    attention_max_output_error: float=.02
    attention_max_map_kl: float=.01
    mlp_max_quantization_error: float=.05
    quant_group_size: int=64
    quant_fused: bool=True
    width_alignment: int=128
    min_mlp_fraction: float=.25
    max_positions: int=128
    probe_examples: int=64
    refresh_calibration: bool=True
    refit_down: bool=True
    ridge: float=1e-4
    temperature: bool=True
    block_error_threshold: float=.05
    strict_bf16: bool=True
    coupled_refinement: bool=True
    require_fused: bool=False

    def validate(self):
        if not 0<=self.savings<1:raise ValueError('Savings must be a fraction in [0,1)')
        if not 0<=self.tolerance<1 or not 0<self.min_mlp_fraction<=1:raise ValueError('Invalid budget bounds')
        if min(self.min_head_dim,self.head_alignment,self.min_deu_rank,self.width_alignment,self.max_positions,self.probe_examples)<1:raise ValueError('Invalid dimension settings')
        if self.head_alignment%2:raise ValueError('RoPE alignment must be even')
        if self.quant_group_size<2 or self.quant_group_size%2:raise ValueError('INT4 group size must be positive and even')
        if not 0<self.deu_high_energy_coverage<=1:raise ValueError('Invalid DEU coverage')
        if self.hybrid_attention_policy not in ('protected','legacy'):raise ValueError('Unknown hybrid attention policy')
        if not 0<=self.attention_max_prune_fraction<1 or not 0<=self.attention_extra_budget_fraction<=1:raise ValueError('Invalid attention protection bounds')
        if min(self.attention_max_output_error,self.attention_max_map_kl,self.mlp_max_quantization_error)<=0:raise ValueError('Action risk thresholds must be positive')
        if not math.isfinite(self.ridge) or self.ridge<=0:raise ValueError('Ridge must be positive')


def sections(model):
    a=sum(tensor_bytes(l.self_attn) for l in model.model.layers)
    m=sum(tensor_bytes(l.mlp) for l in model.model.layers)
    total=tensor_bytes(model)
    return dict(total_bytes=total,attention_bytes=a,mlp_bytes=m,fixed_bytes=total-a-m)


@torch.no_grad()
def shrink_mlp(source,keep,record,*,activation='silu',refit=True,ridge=1e-4):
    device=source.up_proj.weight.device;ids=torch.tensor(keep,dtype=torch.long,device=device)
    def first(layer):return frozen_linear(layer.weight[ids],None if layer.bias is None else layer.bias[ids])
    down=source.down_proj.weight[:,ids].detach().contiguous()
    if refit and len(keep)<source.up_proj.out_features:
        z=record['z'][:,keep].to(device).float();target=record['mlp_y'].to(device).float()
        if source.down_proj.bias is not None:target=target-source.down_proj.bias.float()
        weights=record['weights'].to(device).sqrt()[:,None];z=z*weights;target=target*weights
        # Ridge correction around the retained pretrained weights, rather than a zero prior.
        target=target-z@down.float().T
        n,m=z.shape
        if n<=m:
            gram=z@z.T;lam=ridge*gram.diag().mean().clamp_min(1e-12)
            solution=z.T@torch.linalg.solve(gram+lam*torch.eye(n,device=device),target)
        else:
            gram=z.T@z;lam=ridge*gram.diag().mean().clamp_min(1e-12)
            solution=torch.linalg.solve(gram+lam*torch.eye(m,device=device),z.T@target)
        if not torch.isfinite(solution).all():raise ValueError('Nonfinite Down ridge solution')
        down=(down.float()+solution.T).to(source.down_proj.weight.dtype)
    return ReducedMLP(first(source.gate_proj),first(source.up_proj),frozen_linear(down,source.down_proj.bias),activation)


@torch.no_grad()
def compress(model,guide,settings=None,*,tokenizer=None,progress=None):
    """Mutates one fresh frozen model. Returns JSON metadata; no test data are consumed."""
    settings=settings or CompressionSettings();settings.validate()
    if model.config.model_type not in ('qwen3','llama','mistral'):
        raise ValueError('V14 currently supports Qwen3, LLaMA and Mistral gated RoPE decoders')
    if settings.strict_bf16 and any(p.is_floating_point() and p.dtype!=torch.bfloat16 for p in model.parameters()):
        raise ValueError('V14 savings are relative to a BF16 checkpoint; load torch_dtype=bfloat16')
    if not hasattr(guide,'__len__') or len(guide)==0:raise ValueError('A nonempty re-iterable guide is required')
    if any(hasattr(l.self_attn,'rope_indices') for l in model.model.layers):raise ValueError('Use a fresh checkpoint for each target')
    if settings.hybrid_precision:
        from .hybrid import compress_hybrid
        return compress_hybrid(model,guide,settings,tokenizer=tokenizer,progress=progress)
    if settings.mixed_precision:
        from .mixed import compress_mixed
        return compress_mixed(model,guide,settings,tokenizer=tokenizer,progress=progress)
    if settings.joint_progressive:
        from .progressive import compress_joint
        return compress_joint(model,guide,settings,tokenizer=tokenizer,progress=progress)
    model.eval().requires_grad_(False);before=sections(model);start=time.perf_counter();layers=model.model.layers
    target=math.floor((1-settings.savings)*before['total_bytes'])
    def emit(event,**fields):
        if progress:progress(dict(event=event,**fields))
    if settings.savings==0:
        return dict(version='stripv14',settings=asdict(settings),before=before,after=before,
            requested_savings=0.,actual_savings=0.,target_bytes=target,budget_met=True,layers=[],source_deus=dict(original=0,removed=0),
            quality_accepted=True,compression_seconds=time.perf_counter()-start)
    if target<=before['fixed_bytes']:raise ValueError('Target exceeds the editable-weight feasibility bound')
    emit('capture_teacher_guide')
    records=capture(model,guide,tokenizer,max_positions=settings.max_positions,probes=settings.probe_examples)
    calibration_info=dict(guide_examples=len(guide),examples_seen=int(records[0]['example'].unique().numel()),
        sampled_positions={str(i):len(r['x']) for i,r in records.items()})
    specs=[]
    for i,layer in enumerate(layers):
        specs.extend(deu_specs(layer.self_attn,records[i],i));emit('source_deu_scores',layer=i)
    quota=select_deus(specs,settings.savings,settings.min_deu_rank)
    metadata=[];source_attention={}
    for i,layer in enumerate(layers):
        record=(capture(model,guide,tokenizer,indices=[i],max_positions=settings.max_positions,probes=settings.probe_examples)[i]
                if settings.refresh_calibration else records[i])
        selected=[s for s in specs if s['layer']==i]
        source=layer.self_attn;options=[]
        if settings.coupled_refinement:source_attention[i]=copy.deepcopy(source).cpu()
        # Two value-space candidates use identical source masks and dimensions.
        # Selection is training-guide block error, never the official evaluation split.
        for policy in ('weighted','source'):
            candidate,detail=compile_attention(source,record,selected,alignment=settings.head_alignment,
                min_dim=settings.min_head_dim,couple=settings.couple_score_value,
                temperature=settings.temperature,value_policy=policy)
            candidate.require_fused=settings.require_fused
            layer.self_attn=candidate
            error=probe_error(layer,record)
            if error is not None and not math.isfinite(error):raise ValueError('Nonfinite compiled attention probe')
            options.append((float('inf') if error is None else error,candidate,detail))
            layer.self_attn=source
        error,candidate,detail=min(options,key=lambda row:row[0]);layer.self_attn=candidate
        detail.update(block_probe_relative_squared_error=error,local_quality_accepted=error<=settings.block_error_threshold)
        metadata.append(detail);emit('compile_attention',**detail)
        del source,options,record
    del records
    attention_stage=sections(model)
    emit('capture_mlp_after_attention')
    records=capture(model,guide,tokenizer,max_positions=settings.max_positions,probes=settings.probe_examples)
    keeps,mlp_plan=plan_mlp(records,layers,max(0,tensor_bytes(model)-target),
        alignment=settings.width_alignment,min_fraction=settings.min_mlp_fraction)
    for i,(layer,keep) in enumerate(zip(layers,keeps)):
        record=(capture(model,guide,tokenizer,indices=[i],max_positions=settings.max_positions,probes=settings.probe_examples)[i]
                if settings.refresh_calibration else records[i])
        source=layer.mlp;activation=getattr(model.config,'hidden_act','silu')
        if settings.refresh_calibration and len(keep)<source.up_proj.out_features:
            energy=(record['z'].float().square()*record['weights'][:,None]).sum(0)
            energy*=source.down_proj.weight.detach().float().square().sum(0).cpu()
            keep=sorted(torch.argsort(energy,descending=True,stable=True)[:len(keep)].tolist())
        if len(keep)==source.up_proj.out_features:
            metadata[i].update(mlp_original_width=len(keep),mlp_width=len(keep),mlp_refit=False)
            continue
        candidates=[]
        for refit in ([False,True] if settings.refit_down else [False]):
            candidate=shrink_mlp(source,keep,record,activation=activation,refit=refit,ridge=settings.ridge)
            layer.mlp=candidate;error=probe_error(layer,record);layer.mlp=source
            if error is not None and math.isfinite(error):candidates.append((error,candidate,refit))
        if not candidates:raise ValueError('No finite reduced MLP candidate')
        error,candidate,refit=min(candidates,key=lambda r:r[0]);layer.mlp=candidate
        metadata[i].update(mlp_original_width=source.up_proj.out_features,mlp_width=len(keep),mlp_refit=refit,
            mlp_block_probe_relative_squared_error=error,mlp_local_quality_accepted=error<=settings.block_error_threshold,
            retained_mlp_channels=keep)
        emit('compile_mlp',layer=i,width=len(keep),refit=refit,error=error)
        del source,candidates,record
    del records
    # Revisit attention after MLP reduction using the same source masks and byte shapes.
    # CPU source modules are released layerwise before any deployment measurements.
    if settings.coupled_refinement:
        for i,layer in enumerate(layers):
            old=layer.self_attn;source=source_attention.pop(i).to(next(model.parameters()).device)
            layer.self_attn=source
            record=capture(model,guide,tokenizer,indices=[i],max_positions=settings.max_positions,probes=settings.probe_examples)[i]
            selected=[s for s in specs if s['layer']==i]
            layer.self_attn=old;old_error=probe_error(layer,record)
            options=[(old_error,old,dict(metadata[i]))]
            for policy in ('weighted','source'):
                candidate,detail=compile_attention(source,record,selected,alignment=settings.head_alignment,
                    min_dim=settings.min_head_dim,couple=settings.couple_score_value,
                    temperature=settings.temperature,value_policy=policy)
                candidate.require_fused=settings.require_fused
                layer.self_attn=candidate;error=probe_error(layer,record)
                if error is not None and math.isfinite(error):options.append((error,candidate,detail))
            error,chosen,detail=min(options,key=lambda r:r[0]);layer.self_attn=chosen
            metadata[i].update(detail)
            metadata[i].update(post_mlp_refined=True,post_mlp_initial_attention_error=old_error,block_probe_relative_squared_error=error,
                local_quality_accepted=error<=settings.block_error_threshold)
            emit('refine_attention_through_compressed_mlp',layer=i,error=error)
            del old,source,options,record
    after=sections(model);actual=1-after['total_bytes']/before['total_bytes']
    if after['total_bytes']>target:raise AssertionError('Measured model exceeds target byte budget')
    if actual>settings.savings+settings.tolerance+1e-12:
        raise ValueError(f'No budget match within tolerance: requested {settings.savings}, actual {actual}')
    quality=all(r.get('local_quality_accepted',True) and r.get('mlp_local_quality_accepted',True) for r in metadata)
    return dict(version='stripv14',settings=asdict(settings),before=before,after_attention=attention_stage,after=after,
        requested_savings=settings.savings,actual_savings=actual,target_bytes=target,budget_met=True,
        source_deus=quota,layers=metadata,mlp_plan=mlp_plan,calibration=calibration_info,
        source_deu_masks=[{k:v for k,v in s.items() if k not in ('scores','singular')} for s in specs],
        source_scoring='head-local activation-weighted SVD energy, O-weighted V; normalized per head projection',
        quality_accepted=quality,quality_scope='guide block probes only; held-out task verification recorded separately',
        compression_seconds=time.perf_counter()-start)
