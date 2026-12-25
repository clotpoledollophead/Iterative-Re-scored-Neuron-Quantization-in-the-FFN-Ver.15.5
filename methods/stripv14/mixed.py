"""Full-width BF16/packed-INT4 attention and MLP, with measured whole-model budgets."""
import math,time,copy
from dataclasses import asdict
import torch
from torch import nn
from torch.nn import functional as F
from methods.stripv11.stripv11_layers import PackedW4Linear, tensor_bytes
from .calibration import capture,probe_error


class MixedRowsLinear(nn.Module):
    """Disjoint output rows, original output ordering and unchanged matrix dimensions.

    Only selected INT4 indices persist; BF16 row indices are derived at execution.
    CUDA uses accel's packed W4A16 GEMM without a dense dequantized weight cache.
    """
    def __init__(self,source,indices,group_size=64,clip=1.,fused=True):
        super().__init__();self.in_features=source.in_features;self.out_features=source.out_features
        self.fused=fused
        ids=torch.as_tensor(indices,dtype=torch.long,device=source.weight.device)
        if len(ids)!=len(ids.unique()) or (len(ids) and (int(ids.min())<0 or int(ids.max())>=self.out_features)):
            raise ValueError('Invalid INT4 row membership')
        ids=ids.sort().values
        mask=torch.ones(self.out_features,dtype=torch.bool,device=ids.device);mask[ids]=False
        self.register_buffer('int4_indices',ids)
        self.register_buffer('bf16_weight',source.weight.detach()[mask].clone().contiguous())
        self.register_buffer('bias',None if source.bias is None else source.bias.detach().clone())
        self.int4=PackedW4Linear(source.weight.detach()[ids],group_size,clip)
        self.requires_grad_(False)

    def forward(self,x):
        ids=self.int4_indices;n=len(ids)
        if n and x.is_cuda and self.fused:
            from accel.w4a16 import linear
            low=linear(x,self.int4.packed,self.int4.scales,self.in_features,self.int4.group_size)
        elif n:low=self.int4(x)
        if n==self.out_features:y=low
        elif n==0:y=F.linear(x,self.bf16_weight)
        else:
            mask=torch.ones(self.out_features,dtype=torch.bool,device=x.device);mask[ids]=False
            high_ids=mask.nonzero().flatten()
            y=torch.empty((*x.shape[:-1],self.out_features),device=x.device,dtype=x.dtype)
            y.index_copy_(-1,high_ids,F.linear(x,self.bf16_weight))
            y.index_copy_(-1,ids,low)
        return y if self.bias is None else y+self.bias

    def spec(self):
        return dict(in_features=self.in_features,out_features=self.out_features,
            int4_count=len(self.int4_indices),group_size=self.int4.group_size,bias=self.bias is not None,fused=self.fused)

    @classmethod
    def from_spec(cls,spec,device,dtype):
        # Membership values are loaded from the checkpoint; only buffer shapes matter here.
        source=nn.Linear(spec['in_features'],spec['out_features'],bias=spec['bias'],device=device,dtype=dtype)
        if str(device)=='meta':
            module=cls.__new__(cls);nn.Module.__init__(module)
            module.in_features=spec['in_features'];module.out_features=spec['out_features'];module.fused=spec['fused']
            n=spec['int4_count'];groups=math.ceil(module.in_features/spec['group_size'])
            module.register_buffer('int4_indices',torch.empty(n,dtype=torch.long,device=device))
            module.register_buffer('bf16_weight',torch.empty((module.out_features-n,module.in_features),dtype=dtype,device=device))
            module.register_buffer('bias',torch.empty(module.out_features,dtype=dtype,device=device) if spec['bias'] else None)
            packed=PackedW4Linear.__new__(PackedW4Linear);nn.Module.__init__(packed)
            packed.in_features=module.in_features;packed.out_features=n;packed.group_size=spec['group_size']
            packed.register_buffer('packed',torch.empty((n,groups,spec['group_size']//2),dtype=torch.uint8,device=device))
            packed.register_buffer('scales',torch.empty((n,groups),dtype=torch.float32,device=device))
            module.int4=packed
            return module
        return cls(source,list(range(spec['int4_count'])),spec['group_size'],fused=spec['fused'])


NAMES=('self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj',
       'mlp.gate_proj','mlp.up_proj','mlp.down_proj')
KEYS=('x','x','x','h','mlp_x','mlp_x','z')


def set_projection(layer,name,module):
    parent,child=name.split('.');setattr(getattr(layer,parent),child,module)


@torch.no_grad()
def proposals(layer,record,settings):
    """Input-weighted actual quantization error proposes rows; block probes choose allocation."""
    rows=[]
    for name,key in zip(NAMES,KEYS):
        source=layer.get_submodule(name);x=record[key].to(source.weight.device).float()
        packed=PackedW4Linear(source.weight,settings.quant_group_size)
        delta=packed.weight(source.weight.dtype).float()-source.weight.float()
        error=((x@delta.T).square()*record['weights'].to(x.device)[:,None]).sum(0)
        # Proposal ordering is internal to a projection. Common nonlinear block
        # output error, not these incomparable projection energies, selects splits.
        order=torch.argsort(error,stable=True).cpu().tolist()
        group=math.ceil(source.in_features/settings.quant_group_size)
        saving=source.in_features*source.weight.element_size()-group*(settings.quant_group_size//2+4)-8
        if saving<=0:raise ValueError(f'{name}: packing overhead exceeds per-row saving')
        rows.append(dict(name=name,source=source,order=order,scores=error.cpu(),saving=saving,
            capacity=source.out_features*saving))
    return rows


def choose_rows(rows,required):
    """Greedy proposal of row perturbations per actual saved byte within one module family."""
    import heapq
    heap=[];counts=[0]*len(rows);saved=0
    def offer(i):
        r=rows[i];n=counts[i]
        if n<len(r['order']):heapq.heappush(heap,(float(r['scores'][r['order'][n]])/r['saving'],i))
    for i in range(len(rows)):offer(i)
    while saved<required:
        if not heap:return None
        _,i=heapq.heappop(heap);counts[i]+=1;saved+=rows[i]['saving'];offer(i)
    return {r['name']:r['order'][:n] for r,n in zip(rows,counts)},saved


@torch.no_grad()
def compress_mixed(model,guide,settings,*,tokenizer=None,progress=None):
    from .runtime import sections
    if any(isinstance(m,MixedRowsLinear) for m in model.modules()):raise ValueError('Use a fresh checkpoint for each mixed target')
    start=time.perf_counter();before=sections(model);target=math.floor((1-settings.savings)*before['total_bytes'])
    layers=model.model.layers
    def emit(event,**fields):
        if progress:progress(dict(event=event,algorithm='full_width_mixed_w4a16_v1',**fields))
    # Capacity includes row indices, per-input-group FP32 scales and padding.
    capacities=[];editable=[]
    for layer in layers:
        capacity=0;size=0
        for name in NAMES:
            p=layer.get_submodule(name);g=math.ceil(p.in_features/settings.quant_group_size)
            capacity+=p.out_features*(p.in_features*p.weight.element_size()-g*(settings.quant_group_size//2+4)-8)
            size+=tensor_bytes(p)
        capacities.append(capacity);editable.append(size)
    if before['total_bytes']-target>sum(capacities):raise ValueError('Target infeasible with unchanged dimensions and BF16/INT4 only')
    metadata=[];all_memberships=[];projection_totals={p:dict(original=0,removed=0) for p in 'qkvo'}
    original_weights=0;int4_weights=0
    for i,layer in enumerate(layers):
        emit('capture_progressive_mixed_layer',layer=i)
        record=capture(model,guide,tokenizer,indices=[i],max_positions=settings.max_positions,probes=settings.probe_examples)[i]
        validation=dict(record)
        if len(record['probes'])>=2:validation['probes']=record['probes'][max(1,len(record['probes'])//2):]
        rows=proposals(layer,record,settings);qk_rows=rows[:2];vo_rows=rows[2:4];mlp_rows=rows[4:]
        remaining=max(0,tensor_bytes(model)-target)
        required=min(capacities[i],math.ceil(remaining*editable[i]/sum(editable[i:])))
        required=max(required,remaining-sum(capacities[i+1:]))
        qcap=sum(r['capacity'] for r in qk_rows);vcap=sum(r['capacity'] for r in vo_rows)
        mcap=sum(r['capacity'] for r in mlp_rows)
        qmin=max(0,required-vcap-mcap);qmax=min(required,qcap)
        # QK, VO and MLP budget shares vary independently; final selection uses
        # the same nonlinear teacher-block error for all feasible allocations.
        allocations=[]
        for qbytes in sorted(set(round(qmin+(qmax-qmin)*j/4) for j in range(5))):
            vmin=max(0,required-qbytes-mcap);vmax=min(required-qbytes,vcap)
            for vbytes in sorted(set(round(vmin+(vmax-vmin)*j/4) for j in range(5))):
                allocations.append((qbytes,vbytes))
        options=[];traces=[]
        original_layer_bytes=tensor_bytes(layer);limit=original_layer_bytes-required
        try:
            for qbytes,vbytes in allocations:
                qp=choose_rows(qk_rows,qbytes);vp=choose_rows(vo_rows,vbytes)
                if qp is None or vp is None:continue
                attention_saved=qp[1]+vp[1]
                mp=choose_rows(mlp_rows,max(0,required-attention_saved))
                if mp is None:continue
                membership={**qp[0],**vp[0],**mp[0]};modules={}
                for row in rows:
                    ids=membership[row['name']]
                    module=(MixedRowsLinear(row['source'],ids,settings.quant_group_size,fused=settings.quant_fused)
                            if ids else row['source'])
                    set_projection(layer,row['name'],module);modules[row['name']]=module
                size=tensor_bytes(layer)
                if size>limit:raise AssertionError('Mixed candidate misses its allocated byte target')
                error=probe_error(layer,validation)
                if error is not None and math.isfinite(error):
                    entry=dict(block_error=error,attention_saved_bytes=attention_saved,qk_saved_bytes=qp[1],vo_saved_bytes=vp[1],mlp_saved_bytes=mp[1],saved_bytes=original_layer_bytes-size)
                    traces.append(entry);options.append((error,modules,membership,entry))
                    # Keep a single winner to bound transient memory.
                    options.sort(key=lambda x:x[0]);options=options[:1]
                for row in rows:set_projection(layer,row['name'],row['source'])
            if not options:raise ValueError(f'No finite feasible mixed candidate at layer {i}')
            error,modules,membership,chosen=options[0]
            for name,module in modules.items():set_projection(layer,name,module)
        except BaseException:
            for row in rows:set_projection(layer,row['name'],row['source'])
            raise
        dim=layer.self_attn.head_dim;nq=rows[0]['source'].out_features//dim;nkv=rows[1]['source'].out_features//dim
        detail=[]
        for row in rows:
            source=row['source'];n=len(membership[row['name']]);weights=n*source.in_features
            original_weights+=source.weight.numel();int4_weights+=weights
            detail.append(dict(projection=row['name'],int4_rows=n,total_rows=source.out_features,
                int4_weight_count=weights,total_weight_count=source.weight.numel(),saved_bytes=n*row['saving']))
            all_memberships.append(dict(layer=i,projection=row['name'],indices=membership[row['name']]))
        for p,n in [('q',nq),('k',nkv),('v',nkv),('o',nq)]:projection_totals[p]['original']+=n*dim
        metadata.append(dict(layer=i,original_head_dim=dim,score_dim=dim,value_dim=dim,
            original_q_heads=nq,original_kv_heads=nkv,mlp_original_width=layer.mlp.up_proj.out_features,
            mlp_width=layer.mlp.up_proj.out_features,progressive=True,weight_precisions=[16,4],
            local_quality_accepted=error<=settings.block_error_threshold,
            mlp_local_quality_accepted=error<=settings.block_error_threshold,
            block_probe_relative_squared_error=error,precision_allocation=detail,joint_candidates_mixed=traces,
            joint_candidate_count=len(traces),best_block_error=min(t['block_error'] for t in traces),
            allocation_saved_bytes=chosen['saved_bytes'],validation_probe_examples=len(validation['probes'])))
        emit('commit_progressive_mixed_layer',layer=i,block_error=error,**{k:v for k,v in chosen.items() if k!='block_error'})
        del rows,record,validation,options,modules
    after=sections(model);actual=1-after['total_bytes']/before['total_bytes']
    if after['total_bytes']>target or actual>settings.savings+settings.tolerance+1e-12:
        raise ValueError(f'Mixed byte target mismatch: requested {settings.savings}, actual {actual}')
    return dict(version='stripv14',algorithm='full_width_mixed_w4a16_v1',settings=asdict(settings),before=before,
        after=after,after_attention=dict(after,mlp_bytes=before['mlp_bytes'],total_bytes=after['total_bytes']+before['mlp_bytes']-after['mlp_bytes']),requested_savings=settings.savings,actual_savings=actual,
        target_bytes=target,budget_met=True,layers=metadata,mixed_memberships=all_memberships,
        source_deus=dict(original=sum(v['original'] for v in projection_totals.values()),removed=0,by_projection=projection_totals),
        source_deu_masks=[],mlp_plan=dict(removed_channels=[0]*len(layers)),
        quantized_weight_count=int4_weights,eligible_weight_count=original_weights,
        attention_dimensions_preserved=True,mlp_dimensions_preserved=True,
        quality_accepted=all(r['local_quality_accepted'] for r in metadata),
        quality_scope='Training-only block selection; independent official GISP evaluation',
        compression_seconds=time.perf_counter()-start)
