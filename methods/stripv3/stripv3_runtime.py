"""STRIPv3: native DEU deletion, sparse gain recovery, and shared-latent KV compression.

Single-process BF16 reference implementation. KV uses eager attention, so its
memory objective makes no claim of fused-kernel acceleration.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import math
import os
import time
import statistics
import logging
import re
from tqdm.auto import tqdm

import torch
from torch.nn import functional as F

from methods.stripv3.stripv3_data import read_json, get_rows, check_disjoint, tokenize, tokenizer_fingerprint
from models.stripv3_layer import Linear, SpectralLinear, FactorizedLinear, LatentAttention, export_linear
from models.stripv3_model import (build_model, base_model, validate_architecture, adapter_state,
                                 restore_adapter, replace_module, export_model, load_export)


def add_arguments(parser):
    p = parser.add_argument_group('STRIPv3 trajectory-guided compression')
    p.add_argument('--stripv3_predictions_only', action='store_true', help='Keep trajectory in RAM; save only best evaluation predictions and concise logs')
    p.add_argument('--stripv3_stage', choices=['backbone', 'kv_cache'], default='kv_cache')
    p.add_argument('--stripv3_objective', choices=['latency', 'memory'], default=None)
    p.add_argument('--stripv3_layers', type=int, nargs='+')
    p.add_argument('--stripv3_scale_rank', type=int, default=None, help='Trainable gains per matrix; defaults to lora_rank (no free A/B)')
    p.add_argument('--stripv3_cache_length', type=int, default=2048, help='Batch-one cache length for memory objective')
    p.add_argument('--stripv3_rank_multiple', type=int, default=64)
    p.add_argument('--stripv3_kv_rank_multiple', type=int, default=16)
    p.add_argument('--stripv3_recovery_steps', type=int, default=20)
    p.add_argument('--stripv3_recovery_lr', type=float, default=2e-5)
    p.add_argument('--stripv3_rounds', type=int, default=8)
    p.add_argument('--stripv3_candidates', type=int, default=4)
    p.add_argument('--stripv3_guide_samples', type=int, default=128)
    p.add_argument('--stripv3_max_positions', type=int, default=16)
    p.add_argument('--stripv3_local_tolerance', type=float, default=.01)
    p.add_argument('--stripv3_task_tolerance', type=float, default=.02)
    p.add_argument('--stripv3_retention_tolerance', type=float, default=.02)
    p.add_argument('--stripv3_retention_file', help='Disjoint retention guidance prompt/response JSONL; omitted disables retention')
    p.add_argument('--stripv3_selector', choices=['trajectory', 'activation', 'singular', 'terminal', 'random'], default='trajectory')
    p.add_argument('--stripv3_gain_selection', choices=['activation', 'task_gradient'], default='activation',
                   help='Select the same sparse gain budget using activation energy or cross-view task-gradient signal')
    p.add_argument('--stripv3_screening', choices=['exhaustive', 'proxy'], default='exhaustive',
                   help='Screen every rank, or use bounded diverse proxy proposals before actual model evaluation')
    p.add_argument('--stripv3_benchmark_repeats', type=int, default=5)
    p.add_argument('--stripv3_benchmark_decode_tokens', type=int, default=8)


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def event(path, value):
    with Path(path).open('a') as f:
        f.write(json.dumps(value, allow_nan=False)+'\n')


def split_rows(rows, task):
    """Reject contradictory data before invoking this; content-stable train splits."""
    ordered = sorted(rows, key=lambda row: hashlib.sha256(
        f"ver3|{task}|{' '.join(__import__('unicodedata').normalize('NFKC', row['prompt']).split())}".encode()).hexdigest())
    n = len(ordered)
    a, b, c = int(.8*n), int(.88*n), int(.94*n)
    pools = dict(fit=ordered[:a], guide=ordered[a:b], search=ordered[b:c], audit=ordered[c:])
    if any(not rows for rows in pools.values()):
        raise ValueError('STRIPv3 needs nonempty 80/8/6/6 training splits; supply at least 17 unique examples')
    return pools


def loss_vector(model, examples):
    model.eval()
    device = next(model.parameters()).device
    values = []
    with torch.no_grad():
        for ex in examples:
            ids, labels = ex['input_ids'].to(device), ex['labels'].to(device)
            if not (labels[1:] != -100).any():
                raise ValueError('No supervised next-token positions')
            logits = model(input_ids=ids[None], use_cache=False).logits[0, :-1].float()
            values.append(F.cross_entropy(logits, labels[1:], ignore_index=-100).item())
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError('Nonfinite or empty loss evaluation')
    return values


def fit(model, examples, steps, args, *, recovery=False, snapshot=None, log=None, evaluation=None, metric_logger=None):
    torch.manual_seed(args.seed)  # Paired recovery uses identical dropout/randomness too.
    device = next(model.parameters()).device
    effective = args.per_device_train_batch_size * args.gradient_accumulation_steps
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.stripv3_recovery_lr if recovery else args.learning_rate,
                                 weight_decay=args.weight_decay)
    # Identical seed/minibatches and fresh optimizer for paired recovery branches.
    generator = torch.Generator().manual_seed(args.seed)
    order, cursor = [], 0
    checkpoints = {round(f*steps) for f in (0, .1, .25, .5, .75, 1)}
    if snapshot:
        snapshot(0)
    for step in range(steps):
        if cursor >= len(order):
            order, cursor = torch.randperm(len(examples), generator=generator).tolist(), 0
        indices = order[cursor:cursor+effective]
        cursor += len(indices)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        mean = 0.
        for i in indices:
            ex = examples[i]
            ids, labels = ex['input_ids'].to(device), ex['labels'].to(device)
            logits = model(input_ids=ids[None], use_cache=False).logits[0, :-1].float()
            loss = F.cross_entropy(logits, labels[1:], ignore_index=-100)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite STRIPv3 training loss')
            (loss/len(indices)).backward()
            mean += loss.item()/len(indices)
        norm=torch.nn.utils.clip_grad_norm_(parameters, 1.,error_if_nonfinite=True)
        if not recovery:
            warmup = args.num_warmup_steps
            scale = (step+1)/warmup if warmup and step < warmup else max(0., (steps-step)/max(1, steps-warmup))
            for group in optimizer.param_groups:
                group['lr'] = args.learning_rate*scale
        optimizer.step()
        if log:
            event(log, dict(step=step+1, loss=mean, lr=optimizer.param_groups[0]['lr']))
        if metric_logger and ((step+1)%args.eval_steps==0 or step+1==steps):
            metric_logger.info(json.dumps(dict(type='evaluation',phase='training',step=step+1,
                training_nll=mean,gradient_norm=float(norm),learning_rate=optimizer.param_groups[0]['lr'])))
        if snapshot and step+1 in checkpoints:
            snapshot(step+1)
        if evaluation and ((step+1) % args.eval_steps == 0 or step+1 == steps):
            evaluation(step+1)
    model.eval()


@contextmanager
def deployed(model):
    """Temporarily use actual exported arithmetic for acceptance and timing."""
    swaps = []
    try:
        for name, module in list(model.named_modules()):
            if isinstance(module, SpectralLinear):
                swaps.append((name, module))
                replace_module(model, name, export_linear(module))
        yield
    finally:
        for name, module in swaps:
            replace_module(model, name, module)


def evaluate(model, examples):
    with deployed(model):
        return loss_vector(model, examples)


def mean(values):
    return sum(values)/len(values)


def concise_event(value):
    """Keep performance diagnostics, never native DEU identities or layer names."""
    private={'indices','active','scale_indices','module','modules','verified_targets'}
    return {key:item for key,item in value.items() if key not in private}


def timing(model, example, args):
    """Median end-to-end prefill + fixed-length cached decode, batch size one."""
    device = next(model.parameters()).device
    # Use only the prompt, never answer-derived truncation.
    ids = example['input_ids'][:example['prompt_length']][None].to(device)
    maximum = getattr(model.config, 'max_position_embeddings', 10**9)
    count = min(args.stripv3_benchmark_decode_tokens, maximum-ids.shape[1])
    if count < 1:
        raise ValueError('Benchmark prompt leaves no decoding context')
    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    durations = []
    with deployed(model), torch.no_grad():
        model.eval()
        for iteration in range(args.stripv3_benchmark_repeats+2):
            sync(); start = time.perf_counter()
            out = model(input_ids=ids, use_cache=True)
            for _ in range(count):
                token = out.logits[:, -1].argmax(-1, keepdim=True)
                out = model(input_ids=token, past_key_values=out.past_key_values, use_cache=True)
            sync()
            if iteration >= 2:
                durations.append((time.perf_counter()-start)*1000)
    return statistics.median(durations)


def collect(model, examples, modules, stage, positions):
    """Collect matched response-prediction positions, no model updates."""
    output = {name: [] for name in modules}
    handles, selected = [], None
    for name, module in modules.items():
        if stage == 'backbone':
            def hook(m, inputs, kwargs, name=name):
                x=inputs[0] if inputs else kwargs.get('hidden_states',kwargs.get('x'))
                if x is None:
                    raise ValueError('Missing projection input for STRIPv3 guidance')
                output[name].append(x[0, selected].detach().float().cpu())
            parent_name,_,leaf=name.rpartition('.')
            parent=model.get_submodule(parent_name)
            # Native shared-V attention bypasses v_proj.forward entirely.
            observed=parent if leaf=='v_proj' and isinstance(parent,LatentAttention) else module
            handles.append(observed.register_forward_pre_hook(hook,with_kwargs=True))
        else:
            def observer(k, v, name=name):
                output[name].append(torch.stack((k[0, :, selected].transpose(0, 1),
                                                 v[0, :, selected].transpose(0, 1)), 0).float().cpu())
            module.observer = observer
    try:
        model.eval()
        with torch.no_grad():
            for ex in tqdm(examples, desc=f'STRIPv3 {stage} guidance', unit='sample', dynamic_ncols=True):
                selected = torch.where(ex['labels'][1:] != -100)[0]
                if len(selected) > positions:
                    selected = selected[torch.linspace(0, len(selected)-1, positions).long()]
                selected = selected.to(next(model.parameters()).device)
                model(input_ids=ex['input_ids'][None].to(next(model.parameters()).device), use_cache=False)
    finally:
        for h in handles:
            h.remove()
        for module in modules.values():
            if isinstance(module, LatentAttention):
                module.observer = None
    return {name: torch.cat(parts, 0 if stage == 'backbone' else 1) for name, parts in output.items()}


def percentile(x):
    order = torch.argsort(x, dim=-1, stable=True)
    result = torch.empty_like(x)
    ranks = torch.arange(x.shape[-1], dtype=x.dtype, device=x.device).expand_as(x)/max(1, x.shape[-1]-1)
    return result.scatter_(-1, order, ranks)


class Compression:
    """Native component deletion, sparse gain recovery, and optional latent KV."""
    def __init__(self, model, args, root):
        self.model,self.args,self.root=model,args,Path(root)
        self.stage=args.stripv3_stage
        self.modules={n:m for n,m in model.named_modules() if isinstance(m,SpectralLinear)}
        self.key_modules={}
        self.bases,self.history,self.active,self.groups={},{},{},{}
        for name,m in self.modules.items():
            self.bases[name]=dict(U=m.U, sigma=m.sigma, V=m.V)
            self.active[name]=m.active.clone()
            parent,_,leaf=name.rpartition('.')
            group={'q_proj':'qk','k_proj':'qk','v_proj':'vo','o_proj':'vo',
                   'up_proj':'up_down','down_proj':'up_down'}[leaf]
            self.groups.setdefault(parent+'::'+group,[]).append(name)
        if not self.modules: raise ValueError('No native spectral projections selected')
        if self.stage=='kv_cache':
            selected={name.split('.self_attn.')[0] for name in self.modules if '.self_attn.' in name}
            for name,m in list(model.named_modules()):
                if name.endswith('.self_attn') and name.rsplit('.',1)[0] in selected:
                    wrapper=LatentAttention(m)
                    replace_module(model,name,wrapper)
                    self.key_modules[name+'::key']=wrapper
        self.snapshots=[]
        self.predictions_only = getattr(args, "stripv3_predictions_only", False)
        self.on_accept = None

    def dump(self, name, value):
        if not self.predictions_only:
            dump(self.root/name, value)

    def event(self, name, value):
        value=concise_event(value)
        if not self.predictions_only:
            event(self.root/name, value)
        elif value.get('phase')!='screen' and any(k in value for k in ('guide_damage', 'search_nll', 'screened_candidates')):
            logging.getLogger('stripv3.evaluation').info(json.dumps(dict(type='evaluation', **value)))

    def select_scaling_directions(self, guide):
        self.refresh(guide)
        if getattr(self.args,'stripv3_gain_selection','activation')=='task_gradient':
            self.refresh_task_gradients(guide)
        for name,m in self.modules.items():
            field='task_signal' if ('task_signal' in self.history[name] and
                                   bool(self.history[name]['task_signal'].gt(0).any())) else 'energy'
            selected=torch.argsort(self.history[name][field],descending=True,stable=True)[:len(m.lora_scaling)]
            m.scale_indices.copy_(selected.to(m.scale_indices.device))

    def refresh_task_gradients(self, guide):
        """All-native gain derivatives from X@V and dL/dY@U; no dense dW.

        Only training-derived guidance examples are used. Ranking combines signed
        agreement between two views and gradient amplitude. It does not equate
        large activation energy with task usefulness, or promise an unbiased
        population score after finite-sample selection.
        """
        if len(guide)<2:
            raise ValueError('Task-gradient selection requires at least two guidance examples')
        moments={name:dict(sums=[torch.zeros_like(m.sigma) for _ in range(2)],
                           square=torch.zeros_like(m.sigma)) for name,m in self.modules.items()}
        context={'view':0}
        handles=[]
        was_training=self.model.training
        value_probe_flags=[(m,getattr(m,'full_value_probe',False)) for m in self.key_modules.values()]
        def make_hook(name):
            def hook(module, inputs, output):
                if not output.requires_grad:
                    return
                x=inputs[0].detach()
                view=context['view']
                def backward(derivative):
                    with torch.no_grad():
                        m=self.modules[name]
                        # Project in BF16, then accumulate scores in FP32.
                        z=F.linear(x.to(m.V.dtype),m.V.T).float().reshape(-1,len(m.sigma))
                        d=F.linear(derivative.to(m.U.dtype),m.U.T).float().reshape_as(z)
                        gradient=(z*d).sum(0)*m.sigma.float()
                        moments[name]['sums'][view].add_(gradient)
                        moments[name]['square'].add_(gradient.square())
                output.register_hook(backward)
            return hook
        try:
            self.model.eval()
            for m,_ in value_probe_flags:
                m.full_value_probe=True
            for name,m in self.modules.items():
                handles.append(m.register_forward_hook(make_hook(name)))
            counts=[0,0]
            device=next(self.model.parameters()).device
            for index,ex in enumerate(guide):
                context['view']=index%2
                counts[context['view']]+=1
                self.model.zero_grad(set_to_none=True)
                ids,labels=ex['input_ids'].to(device),ex['labels'].to(device)
                logits=self.model(input_ids=ids[None],use_cache=False).logits[0,:-1].float()
                loss=F.cross_entropy(logits,labels[1:],ignore_index=-100)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite task-gradient guidance loss')
                loss.backward()
            for name,m in self.modules.items():
                values=moments[name]
                a,b=[total/n for total,n in zip(values['sums'],counts)]
                square=values['square']/len(guide)
                epsilon=torch.finfo(square.dtype).eps*square.mean().clamp_min(torch.finfo(square.dtype).tiny)
                agreement=(a*b).clamp_min(0)
                self.history[name].update(gradient_mean=(a+b)*.5,gradient_square=square,
                    task_signal=agreement/(square+epsilon).sqrt().clamp_min(torch.finfo(square.dtype).tiny))
        finally:
            for handle in handles:
                handle.remove()
            for m,flag in value_probe_flags:
                m.full_value_probe=flag
            self.model.zero_grad(set_to_none=True)
            self.model.train(was_training)

    def record(self,step,guide):
        self.snapshots.append(adapter_state(self.model))
        self.refresh(guide)

    def initialize_kv(self,guide):
        if not self.key_modules: return
        samples=collect(self.model,guide,self.key_modules,'kv_cache',self.args.stripv3_max_positions)
        for name,values in samples.items():
            k=values[0].to(next(self.model.parameters()).device, torch.float64)
            covariance=torch.einsum('nhd,nhe->hde',k,k)/k.shape[0]
            eigenvalues,vectors=torch.linalg.eigh(covariance)
            basis=vectors.flip(-1).float()
            self.bases[name]=dict(K=basis)
            self.active[name]=torch.arange(basis.shape[-1], device=basis.device).expand(basis.shape[0],-1).clone()
        final=adapter_state(self.model)
        try:
            for state in self.snapshots:
                restore_adapter(self.model,state)
                self.refresh_keys(guide)
        finally:
            restore_adapter(self.model,final)
        self.refresh_keys(guide)

    def refresh_keys(self,guide):
        if not self.key_modules or not all(n in self.bases for n in self.key_modules): return
        samples=collect(self.model,guide,self.key_modules,'kv_cache',self.args.stripv3_max_positions)
        for name,values in samples.items():
            coords=torch.einsum('nhd,hdr->nhr',values[0].to(self.bases[name]['K'].device),self.bases[name]['K'])
            h=self.history.setdefault(name,{})
            h.setdefault('initial',coords.clone())
            h['variation']=h.get('variation',torch.zeros_like(coords[0]))+(
                (coords-h['last']).square().mean(0) if 'last' in h else 0)
            h.update(last=coords,energy=coords.square().mean(0),
                     activity=(coords-h['initial']).square().mean(0),singular=coords.square().mean(0))

    def refresh(self,guide):
        samples=collect(self.model,guide,self.modules,'backbone',self.args.stripv3_max_positions)
        for name,values in tqdm(samples.items(), desc='STRIPv3 direction statistics', unit='projection', dynamic_ncols=True):
            m=self.modules[name];basis=self.bases[name]
            alpha=torch.zeros_like(basis['sigma'],dtype=torch.float32).scatter(0,m.scale_indices,m.lora_scaling.detach().float())
            energy=((values.to(m.V.device)@basis['V'].float())*basis['sigma'].float()).square().mean(0)
            h=self.history.setdefault(name,{})
            h['variation']=h.get('variation',torch.zeros_like(alpha))+((alpha-h['last']).square() if 'last' in h else 0)
            h.update(last=alpha,energy=energy,activity=alpha.square(),singular=basis['sigma'],alignment=alpha)
        self.refresh_keys(guide)

    def score(self,name):
        h=self.history[name];selector=self.args.stripv3_selector
        if selector=='activation': return h['energy']
        if selector=='singular': return h['singular']
        if selector=='terminal': return h['activity']
        if selector=='random': return torch.rand(h['energy'].shape,generator=torch.Generator().manual_seed(self.args.seed)).to(h['energy'].device)
        return .5*percentile(h['energy'])+.25*percentile(h['activity'])+.25*percentile(h['variation'])

    def proposals(self):
        # Individual and coordinated proposals. Native bases never share an index
        # meaning across Q/K, V/O or up/down. Paired ranks may be different.
        for group,names in self.groups.items():
            options={}
            for name in names:
                m=self.modules[name];active=self.active[name]
                bound=m.in_features*m.out_features/(m.in_features+m.out_features)
                order=active[torch.argsort(self.score(name)[active],descending=True,stable=True)]
                options[name]=[order[:k].sort().values for k in range(self.args.stripv3_rank_multiple,
                    min(len(active),math.ceil(bound)),self.args.stripv3_rank_multiple)]
                for ids in options[name]: yield group,{name:ids}
            if len(names)==2 and all(options.values()):
                # Match ladder progress, not DEU indices or equal absolute ranks.
                count=max(len(options[n]) for n in names)
                seen=set()
                for j in range(count):
                    positions=tuple(round(j*(len(options[n])-1)/max(1,count-1)) for n in names)
                    if positions in seen: continue
                    seen.add(positions)
                    yield group,{n:options[n][i] for n,i in zip(names,positions)}
        for name,m in self.key_modules.items():
            if name not in self.bases: continue
            active=self.active[name];scores=self.score(name)
            order=scores.gather(1,active).argsort(dim=-1,descending=True,stable=True)
            for rank in range(self.args.stripv3_kv_rank_multiple,active.shape[1],self.args.stripv3_kv_rank_multiple):
                yield name,{name:active.gather(1,order[:,:rank]).sort(-1).values}

    def install(self,name,indices):
        old={}
        try:
            for target,ids in indices.items():
                if target in self.modules:
                    m=self.modules[target]
                    old[target]=(m.active,m.compressed)
                    m.active=ids.to(m.active.device);m.compressed=True
                else:
                    m=self.key_modules[target];old[target]=m.key_basis
                    basis=self.bases[target]['K']
                    factors=basis.gather(2,ids[:,None].expand(-1,basis.shape[1],-1))
                    m.key_basis=factors.to(next(self.model.parameters()).device,torch.bfloat16)
        except Exception:
            self.undo(name,old)
            raise
        return old

    def undo(self,name,old):
        for target,state in old.items():
            if target in self.modules:
                self.modules[target].active,self.modules[target].compressed=state
            else: self.key_modules[target].key_basis=state

    def cost(self):
        # Exact exported-state arithmetic; do not merge every dense matrix just
        # to count bytes for each proposed rank.
        result=sum(t.numel()*t.element_size() for t in self.model.state_dict().values())
        for m in self.modules.values():
            result-=sum(t.numel()*t.element_size() for t in m.state_dict().values())
            elements=len(m.active)*(m.in_features+m.out_features) if m.compressed else m.original_weight.numel()
            result+=elements*m.original_weight.element_size()
            if m.bias is not None:
                result+=m.bias.numel()*m.bias.element_size()
        if self.stage=='kv_cache':
            cache=0
            for block in base_model(self.model).model.layers:
                m=block.self_attn;heads=m.config.num_key_value_heads
                k=m.head_dim if not isinstance(m,LatentAttention) or m.key_basis is None else m.key_basis.shape[-1]
                if isinstance(m,LatentAttention) and isinstance(m.v_proj,FactorizedLinear):
                    v=m.v_proj.right.shape[0]
                elif isinstance(m,LatentAttention) and isinstance(m.v_proj,SpectralLinear) and m.v_proj.compressed:
                    v=len(m.v_proj.active)
                else: v=heads*m.head_dim
                cache+=2*(heads*k+v)
            result+=cache*self.args.stripv3_cache_length
        return result

    def proxy_proposals(self,round_index):
        """Bounded, family-diverse shortlist; actual NLL/retention gates stay final.

        Diagonal empirical-Fisher deletion damage is only a ranking proxy. For
        key caches use discarded coordinate energy. These two proxies are not
        numerically interchangeable, so allocate slots by family round-robin.
        """
        cached={}
        for name,h in self.history.items():
            cached[name]={key:value.detach().float().cpu() for key,value in h.items()
                          if key in ('energy','gradient_mean','gradient_square')}
        families={}
        grouped={}
        for name,ids in self.proposals():
            proxy,saving=0.,0
            for target,selected in ids.items():
                selected=selected.detach().cpu()
                h=cached[target]
                if target in self.modules:
                    m=self.modules[target]
                    remaining=torch.zeros(len(m.sigma),dtype=torch.bool)
                    remaining[self.active[target].cpu()]=True
                    remaining[selected]=False
                    if 'gradient_square' in h:
                        gain=torch.ones(len(m.sigma))
                        gain[m.scale_indices.cpu()]+=m.lora_scaling.detach().float().cpu()
                        damage=-gain*h['gradient_mean']+.5*gain.square()*h['gradient_square']
                    else:
                        damage=h['energy']/h['energy'].sum().clamp_min(torch.finfo(torch.float32).tiny)
                    proxy+=float(damage[remaining].sum())
                    old=len(m.active)*(m.in_features+m.out_features) if m.compressed else m.original_weight.numel()
                    saving+=(old-len(selected)*(m.in_features+m.out_features))*m.original_weight.element_size()
                    if self.stage=='kv_cache' and target.endswith('.v_proj'):
                        old_cache=len(m.active) if m.compressed else m.out_features
                        saving+=2*self.args.stripv3_cache_length*(old_cache-len(selected))
                else:
                    m=self.key_modules[target]
                    remaining=torch.zeros_like(h['energy'],dtype=torch.bool)
                    remaining.scatter_(1,self.active[target].cpu(),True)
                    remaining.scatter_(1,selected,False)
                    proxy+=float(h['energy'][remaining].sum()/h['energy'].sum().clamp_min(torch.finfo(torch.float32).tiny))
                    heads,rank=selected.shape
                    old_rank=m.head_dim if m.key_basis is None else m.key_basis.shape[-1]
                    old_basis=0 if m.key_basis is None else m.key_basis.numel()*m.key_basis.element_size()
                    saving+=old_basis-heads*m.head_dim*rank*2+heads*(old_rank-rank)*self.args.stripv3_cache_length*2
            if saving<=0 or not math.isfinite(proxy):
                continue
            family='key' if name in self.key_modules else name.rsplit('::',1)[-1]
            grouped.setdefault((family,name),[]).append((proxy/saving,proxy,saving,name,ids))
        for (family,_),items in grouped.items():
            families.setdefault(family,[]).extend(sorted(items,key=lambda x:x[0])[:2])
        for family in families:
            families[family].sort(key=lambda x:x[0])
        names=sorted(families)
        if not names:
            return []
        names=names[round_index%len(names):]+names[:round_index%len(names)]
        result=[]
        budget=2*self.args.stripv3_candidates
        while len(result)<budget and any(families.values()):
            for family in names:
                if families[family] and len(result)<budget:
                    _,_,_,name,ids=families[family].pop(0)
                    result.append((name,ids))
        return result

    def search(self, pools):
        args, model = self.args, self.model
        reference = mean(evaluate(model, pools['search']))
        retention = mean(evaluate(model, pools['retention'])) if 'retention' in pools else None
        baseline = dict(search_nll=reference, retention_nll=retention, cost=self.cost(),
                        latency_ms=timing(model, pools['guide'][0], args))
        self.dump('reference_metrics.json', baseline)
        accepted = []
        for round_index in range(args.stripv3_rounds):
            if getattr(args,'stripv3_screening','exhaustive')=='proxy':
                self.refresh_task_gradients(pools['guide'])
            current_state = adapter_state(model)
            current_guide = mean(evaluate(model, pools['guide']))
            current_cost = self.cost()
            current_latency = timing(model, pools['guide'][0], args)
            screened = {}
            proposals=self.proxy_proposals(round_index) if getattr(args,'stripv3_screening','exhaustive')=='proxy' else self.proposals()
            screen_count=0
            damage_sum=0.
            minimum_damage=None
            for name, ids in proposals:
                old = self.install(name, ids)
                try:
                    cost = self.cost()
                    latency = timing(model, pools['guide'][0], args) if args.stripv3_objective == 'latency' else None
                    saving = (current_latency-latency) if latency is not None else current_cost-cost
                    if saving <= 0:
                        self.event('search.jsonl', dict(round=round_index, phase='screen', module=name,
                            indices=serialize_indices(ids), cost=cost, latency_ms=latency, saving=saving,
                            passes=False, reason='no_deployment_saving'))
                        continue
                    damage = mean(evaluate(model, pools['guide']))-current_guide
                    screen_count+=1
                    damage_sum+=damage
                    minimum_damage=damage if minimum_damage is None else min(minimum_damage,damage)
                    record = dict(round=round_index, phase='screen', module=name, indices=serialize_indices(ids),
                                  guide_damage=damage, cost=cost, latency_ms=latency, saving=saving)
                    self.event('search.jsonl', record)
                    screened.setdefault(name, []).append((damage, saving, name, ids))
                finally:
                    self.undo(name, old)
            self.event('search.jsonl',dict(round=round_index,phase='screen_summary',screened_candidates=screen_count,
                mean_guide_damage=damage_sum/screen_count if screen_count else None,min_guide_damage=minimum_damage,
                current_cost_bytes=current_cost,cost_ratio_to_reference=current_cost/baseline['cost']))
            shortlist = [item for group in screened.values() for item in sorted(group, key=lambda x:x[0])[:2]]
            shortlist.sort(key=lambda x:x[0]/x[1])
            shortlist = shortlist[:args.stripv3_candidates]
            if not shortlist: break
            fit(model, pools['fit'], args.stripv3_recovery_steps, args, recovery=True)
            control = mean(evaluate(model, pools['search']))
            restore_adapter(model, current_state)
            eligible = []
            for _, _, name, ids in shortlist:
                old = self.install(name, ids)
                try:
                    fit(model, pools['fit'], args.stripv3_recovery_steps, args, recovery=True)
                    value = mean(evaluate(model, pools['search']))
                    ret = mean(evaluate(model, pools['retention'])) if retention is not None else None
                    latency = timing(model, pools['guide'][0], args)
                    saving = current_latency-latency if args.stripv3_objective == 'latency' else current_cost-self.cost()
                    passes = (value-control <= args.stripv3_local_tolerance and value-reference <= args.stripv3_task_tolerance
                              and (ret is None or ret-retention <= args.stripv3_retention_tolerance) and saving > 0)
                    record = dict(round=round_index, phase='recovery', module=name, indices=serialize_indices(ids),
                                  search_nll=value, control_nll=control, retention_nll=ret, latency_ms=latency,
                                  saving=saving, passes=passes)
                    self.event('search.jsonl', record)
                    if passes: eligible.append((saving, value, name, ids, adapter_state(model), record))
                finally:
                    self.undo(name, old)
                    restore_adapter(model, current_state)
            if not eligible: break
            chosen = sorted(eligible, key=lambda x:(-x[0],x[1],x[2]))[0]
            _, _, name, ids, state, record = chosen
            self.install(name, ids)
            self.active.update(ids)
            restore_adapter(model, state)
            accepted.append(record)
            self.event('search.jsonl', dict(record, phase='accept'))
            self.refresh(pools['guide'])
            if self.on_accept:
                self.on_accept(round_index+1)
        self.dump('selected_structure.json', dict(accepted=accepted,
            active={n:serialize_indices(ids) for n,ids in self.active.items()}))
        return baseline, accepted


def serialize_indices(ids):
    if isinstance(ids,dict): return {n:serialize_indices(v) for n,v in ids.items()}
    return [i.tolist() for i in ids] if isinstance(ids, tuple) else ids.tolist()


class BestPredictions:
    """Evaluate every scheduled step; only replace output on strict improvement."""
    def __init__(self, model, tokenizer, rows, args, logger):
        if not rows:
            raise ValueError('Prediction-only training requires evaluation rows')
        self.model, self.tokenizer, self.args, self.logger = model, tokenizer, args, logger
        self.rows = rows[:args.max_eval_samples] if args.max_eval_samples else rows
        self.examples = tokenize(self.rows, tokenizer, args.max_source_length, args.max_target_length, labeled=False)
        self.best = -1.

    def run(self, phase, step):
        model, tokenizer, args = self.model, self.tokenizer, self.args
        device = next(model.parameters()).device
        results = []
        was_training = model.training
        try:
            with deployed(model), torch.no_grad():
                model.eval()
                for row, ex in zip(self.rows, self.examples):
                    ids = ex['input_ids'][None].to(device)
                    output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                        max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1, use_cache=True,
                        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
                    prediction = tokenizer.decode(output[0, ids.shape[1]:], skip_special_tokens=True)
                    # Score the first answer token, accepting punctuation after a label.
                    match = re.match(r'^\s*(yes|no|[a-e1-5])(?=\W|$)', prediction, re.I)
                    label = match.group(1).lower() if match else ''
                    results.append(dict(id=row['id'], prediction=prediction, predicted_label=label,
                                        reference=row['response'], correct=label == row['response'].strip().lower()))
            accuracy = sum(row['correct'] for row in results)/len(results)
            improved = accuracy > self.best
            self.best = max(self.best, accuracy)
            self.logger.info(json.dumps(dict(type='evaluation', phase=phase, step=step,
                accuracy=accuracy, best_accuracy=self.best, samples=len(results), improved=improved)))
            if improved:
                path = Path(args.output_dir)/'predictions.json'
                temporary = path.with_suffix('.json.tmp')
                dump(temporary, dict(accuracy=accuracy, phase=phase, step=step, predictions=results))
                temporary.replace(path)
        finally:
            model.train(was_training)


def main(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from core.tools import get_logger
    if args.torch_dtype != 'bfloat16':
        raise ValueError('STRIPv3 reference requires --torch_dtype bfloat16')
    if int(os.environ.get('WORLD_SIZE','1')) != 1 or args.num_beams != 1:
        raise ValueError('STRIPv3 supports single-process greedy decoding')
    if args.action == 'profile':
        raise ValueError('STRIPv3 needs an actual training trajectory; use action=train or predict, not profile')
    args.stripv3_objective = args.stripv3_objective or ('memory' if args.stripv3_stage == 'kv_cache' else 'latency')
    for name in ('stripv3_rank_multiple','stripv3_kv_rank_multiple','stripv3_candidates','stripv3_guide_samples',
                 'stripv3_max_positions','stripv3_benchmark_repeats','stripv3_benchmark_decode_tokens',
                 'per_device_train_batch_size','gradient_accumulation_steps','stripv3_cache_length'):
        if getattr(args,name) < 1: raise ValueError(f'{name} must be positive')
    for name in ('stripv3_recovery_steps','stripv3_rounds','num_warmup_steps','stripv3_local_tolerance',
                 'stripv3_task_tolerance','stripv3_retention_tolerance'):
        if getattr(args,name) < 0: raise ValueError(f'{name} must be nonnegative')
    if args.action == 'train' and args.adapter_path:
        raise ValueError('STRIPv3 train requires a new run with complete trajectory')
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any((root/n).exists() for n in ('manifest.json','export','trajectory','predictions.json')):
        raise ValueError('Output already contains STRIPv3 artifacts; use a fresh directory')
    set_seed(args.seed)
    predictions_only = args.stripv3_predictions_only
    if predictions_only:
        if args.eval_steps < 1:
            raise ValueError('eval_steps must be positive')
        import datasets
        import transformers
        datasets.disable_progress_bars()
        transformers.utils.logging.enable_progress_bar()
        logger = logging.getLogger('stripv3.evaluation')
        logger.setLevel(logging.INFO)
        logger.propagate = False
        for handler in logger.handlers[:]:
            handler.close()
            logger.removeHandler(handler)
        handler = logging.FileHandler(Path(args.log_dir)/'logging_stripv3.log')
        handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
        logger.addHandler(handler)
        logger.info(json.dumps(dict(type='hyperparameters', **vars(args)), default=str))
    else:
        logger = get_logger('stripv3', args.log_dir)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    started = time.perf_counter()
    if args.action == 'predict':
        path = Path(args.adapter_path)
        path = path/'export' if (path/'export').is_dir() else path
        model, metadata = load_export(path, device)
        tokenizer = AutoTokenizer.from_pretrained(path)
        if tokenizer_fingerprint(tokenizer) != metadata['tokenizer_sha256']:
            raise ValueError('Tokenizer does not match STRIPv3 export')
        if args.dataset_name != metadata['task']:
            raise ValueError('Task differs from STRIPv3 export')
        args.max_source_length, args.max_target_length = metadata['source_length'], metadata['target_length']
        eval_rows = get_rows(args, 'eval')
        if set(metadata['training_ids']) & {r['id'] for r in eval_rows}:
            raise ValueError('Evaluation overlaps STRIPv3 training/selection data')
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name or args.model_name_or_path,
            cache_dir=args.cache_dir, revision=args.strip_revision)
        if tokenizer.eos_token_id is None: raise ValueError('Tokenizer requires EOS')
        if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
        rows = get_rows(args,'fit')
        if args.max_train_samples: rows = rows[:args.max_train_samples]
        pools = split_rows(rows,args.dataset_name)
        if args.stripv3_retention_file:
            from methods.stripv3.stripv3_data import format_rows
            pools['retention'] = format_rows(read_json(args.stripv3_retention_file),args.dataset_name)
        eval_rows = get_rows(args,'eval') if args.validation_file else None
        check_disjoint(dict(pools, **({'eval':eval_rows} if eval_rows is not None else {})))
        if not predictions_only:
            (root/'splits').mkdir()
            for name, data in pools.items(): dump(root/'splits'/f'{name}.json', [r['id'] for r in data])
        metadata = dict(task=args.dataset_name, tokenizer_sha256=tokenizer_fingerprint(tokenizer),
            source_length=args.max_source_length,target_length=args.max_target_length,
            training_ids=[r['id'] for data in pools.values() for r in data], stage=args.stripv3_stage)
        encoded = {name:tokenize(data,tokenizer,args.max_source_length,args.max_target_length) for name,data in tqdm(pools.items(), desc='Tokenizing splits', unit='split')}
        encoded['guide'] = encoded['guide'][:args.stripv3_guide_samples]
        model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, torch_dtype=torch.bfloat16,
            attn_implementation='eager', cache_dir=args.cache_dir, revision=args.strip_revision,
            device_map={'': device})
        validate_architecture(model)
        maximum = getattr(model.config,'max_position_embeddings',10**9)
        if args.max_source_length+args.max_target_length > maximum:
            raise ValueError('Source + target lengths exceed context')
        if len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
            raise ValueError('Tokenizer exceeds model vocabulary')
        layers=args.stripv3_layers or list(range(len(model.model.layers)))
        if any(i<0 or i>=len(model.model.layers) for i in layers): raise ValueError('Invalid stripv3_layers')
        targets=[f'model.layers.{i}.{family}.{proj}' for i in layers
                 for family,projs in (('self_attn',('q_proj','k_proj','v_proj','o_proj')),('mlp',('up_proj','down_proj')))
                 for proj in projs]
        if args.target_modules and set(args.target_modules)!=set(targets):
            raise ValueError('STRIPv3 scales/compresses QKVO/up/down; select blocks with stripv3_layers')
        scale_rank=args.stripv3_scale_rank if args.stripv3_scale_rank is not None else args.lora_rank
        if scale_rank<1: raise ValueError('scale rank must be positive')
        model=build_model(model,targets,r=scale_rank,lora_alpha=1,lora_dropout=0.,bias='none').to(device=device,dtype=torch.bfloat16)
        import transformers
        if not predictions_only:
            dump(root/'manifest.json',dict(arguments=vars(args),torch=str(torch.__version__),transformers=transformers.__version__,
                model_revision=getattr(model.config,'_commit_hash',None),device=device,
                hardware=torch.cuda.get_device_name() if device=='cuda' else 'cpu',
                retention_enabled=bool(args.stripv3_retention_file),dtype='bfloat16',metadata=metadata))
        controller = Compression(model,args,root)
        actual = {n for n,m in base_model(model).named_modules() if isinstance(m,SpectralLinear)}
        if actual != set(targets):
            raise ValueError(f'Unexpected adapter scope: {actual ^ set(targets)}')
        if any(p.requires_grad and not n.endswith('.lora_scaling') for n,p in model.named_parameters()):
            raise ValueError('Unexpected trainable parameters outside STRIPv3 scaling')
        logger.info(json.dumps(dict(type='hyperparameters', svd_dtype='float32', svd_driver='gesvd' if device=='cuda' else 'default', verified_target_count=len(actual),
                                   gain_master_dtype='float32',gain_selection=getattr(args,'stripv3_gain_selection','activation'),
                                   screening=getattr(args,'stripv3_screening','exhaustive'),
                                   trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))))
        best = BestPredictions(model, tokenizer, eval_rows, args, logger) if predictions_only else None
        controller.on_accept = (lambda step:best.run('compression', step)) if best else None
        controller.select_scaling_directions(encoded['guide'])
        steps = args.max_train_steps or math.ceil(len(encoded['fit'])/(args.per_device_train_batch_size*args.gradient_accumulation_steps)*args.num_train_epochs)
        if steps < 1: raise ValueError('Need positive fitting steps')
        logger.info(json.dumps(dict(type='hyperparameters', fitting_steps=steps, split_sizes={k:len(v) for k,v in pools.items()})))
        fit(model,encoded['fit'],steps,args, snapshot=lambda step:controller.record(step,encoded['guide']),
            log=None if predictions_only else root/'train_metrics.jsonl',
            evaluation=(lambda step:best.run('fit',step)) if best else None,metric_logger=logger)
        if args.stripv3_stage == 'kv_cache': controller.initialize_kv(encoded['guide'])
        # Audit reference is computed once, never read by candidate selection.
        audit_reference = evaluate(model,encoded['audit'])
        baseline, accepted = controller.search(encoded)
        audit_final = evaluate(model,encoded['audit'])
        audit_damage = mean(audit_final)-mean(audit_reference)
        audit = dict(reference_nll=mean(audit_reference),final_nll=mean(audit_final),
            damage=audit_damage,passes=audit_damage<=args.stripv3_task_tolerance)
        if predictions_only:
            logger.info(json.dumps(dict(type='evaluation', phase='audit', **audit,
                reference_cost_bytes=baseline['cost'],final_cost_bytes=controller.cost(),accepted_rounds=len(accepted),
                cost_scope='model_plus_cache_bytes_batch1' if args.stripv3_stage=='kv_cache' else 'model_state_bytes')))
            best.run('final', steps)
            return
        dump(root/'audit_metrics.json',audit)
        final_cost, final_latency = controller.cost(),timing(model,encoded['guide'][0],args)
        model = export_model(model)
        dump(root/'benchmark.json',dict(reference=baseline,final_cost=final_cost,final_latency_ms=final_latency,
            cost_unit='model_plus_cache_bytes_batch1' if args.stripv3_stage=='kv_cache' else 'model_state_bytes',
            accepted_rounds=len(accepted),preparation_seconds=time.perf_counter()-started,
            deployment_state_bytes=sum(t.numel()*t.element_size() for t in model.state_dict().values()),
            kv_basis_bytes=sum(t.numel()*t.element_size() for n,t in model.state_dict().items()
                               if n.endswith(('key_basis','value_basis'))),
            workload='batch1 guide[0] prompt prefill + fixed cached decode',
            decode_tokens=args.stripv3_benchmark_decode_tokens,cache_length=args.stripv3_cache_length,kv_kernel='eager_reference',dtype='bfloat16'))
    if eval_rows is not None:
        if args.max_eval_samples: eval_rows = eval_rows[:args.max_eval_samples]
        examples = tokenize(eval_rows,tokenizer,args.max_source_length,args.max_target_length,labeled=False)
        results = []
        model.eval()
        with torch.no_grad():
            for row,ex in zip(eval_rows,examples):
                ids = ex['input_ids'][None].to(device)
                if ids.shape[1]+args.max_new_tokens > getattr(model.config,'max_position_embeddings',10**9):
                    raise ValueError('Prediction exceeds model context')
                output = model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=args.max_new_tokens,
                    do_sample=False,num_beams=1,use_cache=True,pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
                results.append(dict(id=row['id'],prediction=tokenizer.decode(output[0,ids.shape[1]:],skip_special_tokens=True),reference=row['response']))
        dump(root/'predictions.json',results)
    dump(root/'run_config.json',vars(args))
    logger.info('STRIPv3 %s complete: %s',args.action,root)
