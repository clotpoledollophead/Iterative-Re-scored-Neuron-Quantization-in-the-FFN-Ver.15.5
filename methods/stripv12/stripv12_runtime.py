"""Frozen Qwen3 MLP component allocation. See ver12.md."""
import csv
import heapq
import json
import math
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from core.strip_common import evaluate, make_logger as structured_logger
from methods.stripv11.stripv11_layers import svd, tensor_bytes
from methods.stripv11.stripv11_select import STOPWORDS

MODES = ('stripv12_activation', 'stripv12_semantic', 'stripv12_sensitivity')
BITS = (2, 4, 8, 16)
PROJS = ('gate_proj', 'up_proj', 'down_proj')


def prepare(args):
    if args.adapter_path or args.torch_dtype not in (None, 'bfloat16') or args.max_eval_samples is not None:
        raise ValueError('V12 requires frozen BF16 weights and the full evaluation split')
    if args.stripv12_samples < 1 or not 0 <= args.stripv12_lambda < math.inf:
        raise ValueError('Invalid V12 calibration settings')
    from mlp_baselines import LENGTH
    if args.task_name not in LENGTH:
        raise ValueError(f'V12 requires a reasoning task from {list(LENGTH)}')
    if args.max_length is None:
        args.max_length = LENGTH[args.task_name]
    data = Path('cache/stripv6_reasoning_matched_raw')
    args.train_file = args.train_file or str(data/f'{args.task_name}-train.jsonl')
    args.validation_file = args.validation_file or str(data/f'{args.task_name}-eval.jsonl')
    args.torch_dtype = 'bfloat16'
    args.reasoning_input_format = 'prompt_response'
    import os
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from methods.stripv12.stripv12_paths import task_dir
    args.stripv12_run = (getattr(args,'stripv12_run',None) or os.environ.get('V12_RUN')
                        or 'precision_stages_v3_'+datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S_%f'))
    if Path(args.stripv12_run).name != args.stripv12_run or args.stripv12_run in ('.','..'):
        raise ValueError('stripv12_run must be a single directory name')
    for key, root in [('output_dir','outputs'), ('log_dir','logs')]:
        value = getattr(args,key)
        path = (task_dir(root,args.model_name_or_path,args.task_name,args.mode,args.stripv12_run)
                if value in (None,'logs','outputs/lora') else Path(value))
        path.mkdir(parents=True, exist_ok=True)
        setattr(args, key, str(path))


def make_logger(args):
    return structured_logger(args, mode=args.mode)


def log_record(logger, event_type, **fields):
    logger.info(json.dumps(dict(type=event_type, **fields), indent=2, default=str))


class Rows(nn.Module):
    """One independently packed row per component."""
    def __init__(self, x, bits):
        super().__init__()
        self.bits, self.width = bits, x.size(1)
        if bits == 16:
            self.register_buffer('codes', x.bfloat16().contiguous())
            return
        blocks = F.pad(x.float(), (0, -self.width % 64)).reshape(len(x), -1, 64)
        limit = 3 if bits == 2 else (1 << (bits-1))-1
        scale = blocks.abs().amax(-1) / limit
        if bits != 2:
            scale.masked_fill_(scale == 0, 1)
        self.register_buffer('scale', scale)
        z = blocks / scale.masked_fill(scale == 0, 1).unsqueeze(-1)
        if bits == 2:
            code = (z > -2).byte() + (z > 0).byte() + (z > 2).byte()
        else:
            code = (z.round().clamp(-limit, limit) + limit).byte()
        n = 8 // bits
        packed = code[..., ::n].clone()
        for j in range(1,n):
            packed |= code[..., j::n] << (bits*j)
        self.register_buffer('codes', packed.contiguous())

    def unpack(self):
        if self.bits == 16:
            return self.codes.float()
        b = self.bits
        values = torch.stack([(self.codes >> i) & ((1 << b)-1)
                              for i in range(0,8,b)], -1).flatten(-2).float()
        values = values*2-3 if b == 2 else values-((1 << (b-1))-1)
        return (values*self.scale.unsqueeze(-1)).flatten(1)[:, :self.width]


class Projection(nn.Module):
    def __init__(self, ut, sigma, vt, assignment, bias=None):
        super().__init__()
        self.groups = nn.ModuleList()
        self.register_buffer('bias',None if bias is None else bias.detach().clone())
        for b in BITS:
            ids = [i for i, value in enumerate(assignment) if value == b]
            if ids:
                group = nn.Module()
                group.left = Rows(ut[ids], b)
                group.right = Rows(vt[ids], b)
                group.register_buffer('sigma', sigma[ids].bfloat16())
                self.groups.append(group)

    def forward(self, x):
        result = 0
        for group in self.groups:
            h = F.linear(x, group.right.unpack().to(x.dtype))
            result = result + F.linear(h * group.sigma, group.left.unpack().to(x.dtype).T)
        return result if self.bias is None else result+self.bias


def costs(m, n):
    groups = math.ceil(m/64) + math.ceil(n/64)
    return [groups*(8*b+4)+2 for b in BITS[:-1]] + [2*(m+n)+2]


def losses(mode, ut, s, vt, x, fmt, strength):
    a = (x.float() @ vt.T)*s
    energy = a.square().mean(0)
    if mode == 'stripv12_sensitivity':
        result = []
        for b in BITS:
            left = Rows(ut,b).unpack()
            c = (x.float() @ Rows(vt,b).unpack().T)*s.bfloat16().float()
            # Accumulate the quadratic terms in FP64 to limit cancellation.
            u, v = ut.double(), left.double()
            p, q = a.double(), c.double()
            error = (p.square().mean(0)*u.square().sum(1)
                     + q.square().mean(0)*v.square().sum(1)
                     - 2*(p*q).mean(0)*(u*v).sum(1))
            result.append(error.clamp_min(0))
        return torch.stack(result,1)
    if mode == 'stripv12_semantic':
        ratio = torch.full_like(energy, .5)
        if fmt.any() and (~fmt).any():
            sem = a[~fmt].square().mean(0)
            total = sem + a[fmt].square().mean(0)
            ratio = torch.where(total > 0, sem/total, ratio)
        energy = energy*(1+strength*ratio)
    return torch.stack([energy * 2.**(-2*b) for b in BITS],1)


def allocate(items, budget):
    # Each item is a pair of four losses and four byte costs.
    chosen = [0]*len(items)
    remaining = budget - sum(c[0] for _,c in items)
    if remaining < 0:
        raise ValueError(f'INT2 exceeds the MLP byte budget by {-remaining} bytes')
    heap = []
    def offer(i):
        loss, cost = items[i]
        old = chosen[i]
        options = [((loss[j]-loss[old])/(cost[j]-cost[old]), i, j)
                   for j in range(old+1,4) if loss[j]<loss[old]
                   and 0 < cost[j]-cost[old] <= remaining]
        if options:
            heapq.heappush(heap,min(options))
    for i in range(len(items)):
        offer(i)
    while heap:
        _,i,j = heapq.heappop(heap)
        cost = items[i][1]
        delta = cost[j]-cost[chosen[i]]
        if delta <= remaining:
            remaining -= delta
            chosen[i] = j
        offer(i)
    return [BITS[j] for j in chosen], budget-remaining


def collect(model, loader, tokenizer, device, layer_index=None):
    layers = model.backbone.model.layers
    captures = {(i,p): [] for i in (range(len(layers)) if layer_index is None else [layer_index]) for p in ('gate_proj','down_proj')}
    flags = []
    handles = []
    def capture(key):
        def hook(module, inputs):
            captures[key].append(inputs[0][visible].cpu())
        return hook
    try:
        for key in captures:
            i,p = key
            handles.append(getattr(layers[i].mlp,p).register_forward_pre_hook(capture(key)))
        for batch in loader:
            visible = batch['attention_mask'].to(device).bool()
            for ids, mask in zip(batch['input_ids'],batch['attention_mask']):
                tokens = [tokenizer.decode([idx], clean_up_tokenization_spaces=False)
                          for idx in ids[mask.bool()].tolist()]
                for j,t in enumerate(tokens):
                    label = (t.strip() in list('ABCDE12345') and j+1<len(tokens)
                             and tokens[j+1].startswith(':') and (j==0 or tokens[j-1].endswith('\n')))
                    flags.append(label or '\n' in t or ':' in t or t.strip().lower() in STOPWORDS)
            model(**{k:v.to(device) for k,v in batch.items()})
    finally:
        for handle in handles:
            handle.remove()
    return captures, torch.tensor(flags,device=device,dtype=torch.bool)


PRECISION_STAGES = (16,8,4)


def stage_assignment(final_assignment, stage):
    """Monotone downgrade; each component stops at its allocated final precision."""
    if stage not in (16,8,4,2) or any(b not in BITS for b in final_assignment):
        raise ValueError('Invalid precision stage or component assignment')
    return [max(b,stage) for b in final_assignment]


def quarter_assignment(component_losses):
    """Nested 75%, 50%, 25% downgrades, minimizing incremental measured/proxy loss."""
    count=len(component_losses)
    if count%4:
        raise ValueError('Equal quarters require a component count divisible by four')
    chosen=[16]*count
    eligible=list(range(count))
    for old,new,numerator in ((16,8,3),(8,4,2),(4,2,1)):
        target=count*numerator//4
        eligible=sorted(eligible,key=lambda i: (
            component_losses[i][BITS.index(new)]-component_losses[i][BITS.index(old)],i))[:target]
        for i in eligible:
            chosen[i]=new
    assert all(chosen.count(b)==count//4 for b in BITS)
    return chosen


def third_assignment(component_losses):
    """Global nested downgrades with exact equal final counts for 16, 8 and 4."""
    count=len(component_losses)
    if count%3:
        raise ValueError('Equal thirds require a total component count divisible by three')
    chosen=[16]*count
    eligible=list(range(count))
    for old,new,numerator in ((16,8,2),(8,4,1)):
        eligible=sorted(eligible,key=lambda i: (
            component_losses[i][BITS.index(new)]-component_losses[i][BITS.index(old)],i))[:count*numerator//3]
        for i in eligible:
            chosen[i]=new
    assert chosen.count(2)==0
    assert all(chosen.count(b)==count//3 for b in (4,8,16))
    return chosen


@torch.no_grad()
def run(model, guide, official, args, logger, *, tokenizer, symbols, **kwargs):
    model.eval().requires_grad_(False)
    device = next(model.parameters()).device
    root = Path(args.output_dir)
    layers = model.backbone.model.layers
    budget = sum(p.weight.shape[0]*math.ceil(p.weight.shape[1]/64)*36
                 for layer in layers for p in [getattr(layer.mlp,n) for n in PROJS])
    from methods.stripv12.stripv12_step_report import write as write_steps
    version = getattr(args, 'experiment_version', 'v12-v5_global_thirds') + ' | complete-model 16 > 8 > 4'
    total_components=sum(min(getattr(layer.mlp,n).weight.shape) for layer in layers for n in PROJS)
    original_mlp_bytes=sum(tensor_bytes(layer.mlp) for layer in layers)
    def measure():
        score,predictions=evaluate(model,official,device)
        logits,targets=predictions
        if score['samples']!=len(official.dataset) or len(targets)!=len(official.dataset) or not torch.isfinite(logits).all():
            raise ValueError('Every precision-stage score must evaluate the complete original split')
        return score,predictions
    baseline,_=measure()
    history=[dict(step=0,stage='original_dense_bf16',stage_bits=16,representation='dense',
        int2=0,int4=0,int8=0,bf16=total_components,accuracy=baseline['accuracy'],delta_pp=0.,
        delta_from_original_pp=0.,samples=baseline['samples'],applied_mlp_bytes=original_mlp_bytes)]
    write_steps(history,root,args.log_dir,version)
    log_record(logger,'implementation',version=version,precision_stages=list(PRECISION_STAGES),
        calibration='Original teacher guide inputs; nested global 2/3 then 1/3 downgrades; final 16/8/4 each 1/3; INT2 disabled',
        changes='Global equal thirds for BF16/INT8/INT4; adaptive layer shares; no storage cap')
    # Source SVD factors are kept only in host RAM. No tensor/checkpoint file is
    # written. Requantize each stage from the SAME FP32 source, avoiding cascaded
    # requantization errors and preserving matched comparisons.
    cache=[]
    global_items=[]
    with (root/'allocation.csv').open('w') as f,(root/'component_scores.csv').open('w') as g:
        table,detail=csv.writer(f),csv.writer(g)
        table.writerow(['layer','projection','component','bits','bytes','loss'])
        detail.writerow(['layer','projection','component','loss2','loss4','loss8','loss16'])
        for i,layer in enumerate(layers):
            captures,fmt=collect(model,guide,tokenizer,device,i)
            items=[];specs=[];layer_budget=0
            for name in PROJS:
                proj=getattr(layer.mlp,name)
                m,n=proj.weight.shape
                layer_budget+=m*math.ceil(n/64)*36
                key=(i,'gate_proj' if name=='up_proj' else name)
                x=torch.cat(captures[key]).to(device)
                u,sigma,vt=svd(proj.weight)
                score=losses(args.mode,u.T,sigma,vt,x,fmt,args.stripv12_lambda)
                if not torch.isfinite(score).all():raise ValueError('Nonfinite calibration scores')
                specs.append(dict(layer=i,projection=name,ut=u.T.contiguous().cpu(),sigma=sigma.cpu(),
                    vt=vt.contiguous().cpu(),bias=None if proj.bias is None else proj.bias.detach().cpu().clone(),
                    start=len(items),count=len(sigma)))
                items.extend((row,costs(m,n)) for row in score.tolist())
                del x,u,sigma,vt,score
            for spec in specs:
                start,count=spec.pop('start'),spec.pop('count')
                spec['start']=len(global_items)
                spec['count']=count
                global_items.extend(items[start:start+count])
                cache.append(spec)
            log_record(logger,'calibration_layer',layer=i,
                       calibration_tokens=len(fmt),teacher_unchanged=True)
            del specs,captures,items
        all_final=third_assignment([loss for loss,cost in global_items])
        for spec in cache:
            start,count=spec.pop('start'),spec.pop('count')
            selected=all_final[start:start+count]
            spec['final_assignment']=selected
            for j,b in enumerate(selected):
                loss,cost=global_items[start+j]
                table.writerow([spec['layer'],spec['projection'],j,b,cost[BITS.index(b)],loss[BITS.index(b)]])
                detail.writerow([spec['layer'],spec['projection'],j,*loss])
            log_record(logger,'global_allocation',layer=spec['layer'],projection=spec['projection'],
                       counts={b:selected.count(b) for b in BITS})
        f.flush();g.flush()
    del global_items
    previous=[[16]*len(spec['final_assignment']) for spec in cache]
    stage_counts=[]
    for stage in PRECISION_STAGES:
        aggregate={b:0 for b in BITS};actual=0
        for j,spec in enumerate(cache):
            selected=stage_assignment(spec['final_assignment'],stage)
            if any(new>old for old,new in zip(previous[j],selected)):
                raise AssertionError('A component precision increased during a downgrade stage')
            if any((old,new) not in ((16,16),(16,8),(8,8),(8,4),(4,4),(4,2),(2,2))
                   for old,new in zip(previous[j],selected)):
                raise AssertionError('An intermediate precision stage was skipped')
            bias=None if spec['bias'] is None else spec['bias'].to(device)
            module=Projection(spec['ut'].to(device),spec['sigma'].to(device),spec['vt'].to(device),selected,bias).eval()
            setattr(layers[spec['layer']].mlp,spec['projection'],module)
            size=tensor_bytes(module);actual+=size
            counts={b:selected.count(b) for b in BITS}
            for b in BITS:aggregate[b]+=counts[b]
            stage_counts.append(dict(stage_bits=stage,layer=spec['layer'],projection=spec['projection'],
                int2=counts[2],int4=counts[4],int8=counts[8],bf16=counts[16],projection_bytes=size))
            previous[j]=selected
        if stage==4 and (aggregate[2]!=0 or any(aggregate[b]!=total_components//3 for b in (4,8,16))):
            raise AssertionError('Final BF16/INT8/INT4 counts must be equal thirds, without INT2')
        current,(logits,targets)=measure()
        row=dict(step=len(history),stage=f'precision_{stage}',stage_bits=stage,representation='svd',
            int2=aggregate[2],int4=aggregate[4],int8=aggregate[8],bf16=aggregate[16],
            accuracy=current['accuracy'],delta_pp=100*(current['accuracy']-history[-1]['accuracy']),
            delta_from_original_pp=100*(current['accuracy']-baseline['accuracy']),samples=current['samples'],applied_mlp_bytes=actual)
        history.append(row)
        write_steps(history,root,args.log_dir,version)
        with (root/'stage_precision_counts.csv').open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(stage_counts[0]));writer.writeheader();writer.writerows(stage_counts)
        with (root/f'predictions_stage_{stage}.jsonl').open('w') as stream:
            for k,(prediction,target) in enumerate(zip(logits.argmax(-1).tolist(),targets.tolist())):
                print(json.dumps(dict(id=k,stage_bits=stage,prediction=symbols[prediction],reference=symbols[target])),file=stream)
        log_record(logger,'precision_stage',**row)
    result=dict(version='v12-v5_global_thirds',mode=args.mode,task=args.task_name,model=args.model_name_or_path,
        optimization_steps=0,storage_cap_enabled=False,dense_int4_reference_bytes=budget,mlp_bytes=actual,model_tensor_bytes=tensor_bytes(model),
        format_tokens=int(fmt.sum()),calibration_tokens=len(fmt),component_counts={b:all_final.count(b) for b in BITS},
        baseline=baseline,precision_stages=history,precision_policy='max(final_component_bits, stage_bits)',
        stage_scope='complete_model',**current)
    # Retain the original final-prediction/metrics filenames for existing tables.
    (root/'predictions.jsonl').write_text((root/'predictions_stage_4.jsonl').read_text())
    (root/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    log_record(logger,'evaluation',**result)
    return result
