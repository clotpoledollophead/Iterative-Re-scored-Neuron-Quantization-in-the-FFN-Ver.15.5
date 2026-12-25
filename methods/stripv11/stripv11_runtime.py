"""STRIPv11: SVD-guided channel partition into one complete BF16 MLP and one complete W4 MLP."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from core.strip_common import evaluate, log_record, make_logger as structured_logger
from methods.stripv11.stripv11_layers import SplitPrecisionMLP, svd, tensor_bytes
from methods.stripv11.stripv11_select import token_catalog, collect, collect_many, scores, neuron_scores
from methods.stripv11.stripv11_budget import allocate, retry_plans


def add_arguments(parser):
    g=parser.add_argument_group('STRIPv11 MLP-only, no training or checkpoint saving')
    g.add_argument('--stripv11_guide_samples',type=int,default=16)
    g.add_argument('--stripv11_search_samples',type=int,default=512)
    g.add_argument('--stripv11_verify_samples',type=int,default=128)
    g.add_argument('--stripv11_final_eval_only',action='store_true')
    g.add_argument('--stripv11_round_global_budget',action='store_true')
    g.add_argument('--stripv11_global_int4_fraction',type=float,default=.5)
    g.add_argument('--stripv11_min_int4_channels',type=int,default=64)
    g.add_argument('--stripv11_format_categories',nargs='+',choices=('newline','colon','stopwords'),default=['newline','colon','stopwords'])
    g.add_argument('--stripv11_format_coverage',type=float,default=.8)
    g.add_argument('--stripv11_min_enrichment',type=float,default=1.0)
    g.add_argument('--stripv11_min_stability',type=float,default=0.0)
    g.add_argument('--stripv11_vocab_reference_samples',type=int,default=512)
    g.add_argument('--stripv11_positions_per_example',type=int,default=16)
    g.add_argument('--stripv11_calibration_positions',type=int,default=256)
    g.add_argument('--stripv11_group_size',type=int,default=64)
    g.add_argument('--stripv11_quant_clips',type=float,nargs='+',default=[1.0,.99])
    g.add_argument('--stripv11_max_accuracy_drop',type=float,default=.01)
    g.add_argument('--stripv11_max_kl',type=float,default=.02)
    g.add_argument('--stripv11_max_mlp_error',type=float,default=.05)
    g.add_argument('--stripv11_reconstruction_tolerance',type=float,default=1e-6)


def prepare(args):
    if args.adapter_path or args.time or args.action!='train':
        raise ValueError('STRIPv11 uses the frozen pretrained LM; no adapters, training or prediction checkpoints')
    if args.torch_dtype!='bfloat16':
        raise ValueError('STRIPv11 uses a BF16 branch and a packed INT4 branch; use torch_dtype=bfloat16')
    if args.max_eval_samples is not None:
        raise ValueError('STRIPv11 requires the complete original evaluation split')
    if not 0<args.stripv11_global_int4_fraction<1:
        raise ValueError('The global INT4 channel fraction must be strictly between 0 and 1')
    if args.stripv11_min_int4_channels<1:
        raise ValueError('Both small MLPs must have positive width')
    if not 0<args.stripv11_format_coverage<=1 or not 0<=args.stripv11_min_stability<=1:
        raise ValueError('Invalid protected coverage/stability')
    if args.stripv11_min_enrichment<0 or any(not 0<c<=1 for c in args.stripv11_quant_clips):
        raise ValueError('Invalid enrichment or quantization clip')
    if args.stripv11_group_size<2 or args.stripv11_group_size%2:
        raise ValueError('W4 group size must be even and >=2')
    if min(args.stripv11_guide_samples,args.stripv11_search_samples,args.stripv11_verify_samples,
           args.stripv11_vocab_reference_samples,args.stripv11_positions_per_example,args.stripv11_calibration_positions)<1:
        raise ValueError('Calibration and split sizes must be positive')
    if not 0<=args.stripv11_max_accuracy_drop<=1 or min(args.stripv11_max_kl,args.stripv11_max_mlp_error,args.stripv11_reconstruction_tolerance)<0:
        raise ValueError('Acceptance tolerances must be nonnegative')
    if args.target_modules and set(args.target_modules)!={'up_proj','gate_proj','down_proj'}:
        raise ValueError('STRIPv11 partitions the MLP Gate/Up/Down together')
    args.target_modules=['gate_proj','up_proj','down_proj']
    # Reuse the original pure-prompt data/scoring runner without changing splits.
    args.stripv6_guide_samples=args.stripv11_guide_samples
    args.stripv6_search_samples=args.stripv11_search_samples
    args.stripv6_verify_samples=args.stripv11_verify_samples
    args.reasoning_input_format='prompt_response'


def make_logger(args):return structured_logger(args,mode='stripv11')


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name('.'+path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def write_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=fields)
    writer.writeheader();writer.writerows(rows)
    path=Path(path);tmp=path.with_name('.'+path.name+'.tmp')
    tmp.write_text(stream.getvalue());tmp.replace(path)


@torch.no_grad()
def reconstruction_error(block,int4_ids,records):
    """FP32 algebra check: two unquantized complete narrow MLPs sum to original."""
    device=block.up_proj.weight.device
    fmt=torch.tensor(int4_ids,dtype=torch.long,device=device)
    chosen=set(int4_ids)
    content=torch.tensor([j for j in range(block.up_proj.weight.shape[0]) if j not in chosen],device=device)
    def bias(layer,ids=None):
        if layer.bias is None:return None
        return layer.bias.float() if ids is None else layer.bias[ids].float()
    worst=0.0
    for rec in records:
        x=rec['x'].to(device).float()
        target=F.linear(block.act_fn(F.linear(x,block.gate_proj.weight.float(),bias(block.gate_proj)))*
            F.linear(x,block.up_proj.weight.float(),bias(block.up_proj)),block.down_proj.weight.float(),bias(block.down_proj))
        result=torch.zeros_like(target)
        for ids in (fmt,content):
            gate=block.act_fn(F.linear(x,block.gate_proj.weight[ids,:].float(),bias(block.gate_proj,ids)))
            up=F.linear(x,block.up_proj.weight[ids,:].float(),bias(block.up_proj,ids))
            result+=F.linear(gate*up,block.down_proj.weight[:,ids].float())
        if block.down_proj.bias is not None:result+=block.down_proj.bias.float()
        error=(result-target).square().sum()/target.square().sum().clamp_min(1e-30)
        worst=max(worst,float(error))
    return worst


@torch.no_grad()
def local_error(candidate,records,device):
    values=[]
    for rec in records:
        output=candidate(rec['x'].to(device)).float()
        target=rec['y'].to(device).float()
        w=rec['weights'].to(device)
        values.append(float(((output-target).square().sum(-1)*w).sum()/(target.square().sum(-1)*w).sum().clamp_min(1e-30)))
    return sum(values)/len(values)


def comparison(result,reference):
    score,(logits,targets)=result
    teacher,teacher_targets=reference
    if not torch.equal(targets,teacher_targets):raise ValueError('Evaluation ordering changed')
    logits=logits.float();teacher=teacher.float()
    p=teacher.softmax(-1)
    divergence=(p*(teacher.log_softmax(-1)-logits.log_softmax(-1))).sum(-1).mean()
    return dict(**score,loss=float(F.cross_entropy(logits,targets)),teacher_kl=max(0.0,float(divergence)))


def allowed(score,baseline,args):
    return (all(math.isfinite(score[k]) for k in ('accuracy','teacher_kl','loss')) and
            score['accuracy']>=baseline['accuracy']-args.stripv11_max_accuracy_drop and
            score['teacher_kl']<=args.stripv11_max_kl)


def save_progress(points,rounds,args):
    Path(args.log_dir).mkdir(parents=True,exist_ok=True)
    root=Path(args.output_dir);root.mkdir(parents=True,exist_ok=True)
    write_json(root/'curve_points.json',points);write_json(root/'round_details.json',rounds)
    write_csv(root/'curve_points.csv',points)
    if getattr(args,'stripv11_final_eval_only',False):
        return
    mix=[]
    for row in rounds:
        mix.append(dict(round=row['round'],layer=row['layer'],q_proj_count=0,k_proj_count=0,v_proj_count=0,o_proj_count=0,
                        up_proj_count=1,gate_proj_count=1,down_proj_count=1,up_proj_share=1/3,gate_proj_share=1/3,down_proj_share=1/3,accepted=row['accepted']))
    write_csv(root/'projection_mix.csv',mix)
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from methods.stripv6.stripv6_runtime import reading_guide
    fig=Figure(figsize=(12,5));FigureCanvasAgg(fig);ax=fig.subplots()
    ax.plot([p['processed_layers'] for p in points],[100*p['accuracy'] for p in points],'o-',label=f'Complete {points[0]["source_split"]}: N={points[0]["samples"]:,}')
    ax.set(xlabel='Cumulative MLP layers processed (0 = frozen original model)',ylabel='Complete-split classification accuracy (%)',
           title=f'STRIPv11 | {args.model_name_or_path.split("/")[-1]} | {args.task_name.upper()}')
    ax.grid(alpha=.25);ax.legend(fontsize=9)
    reading_guide(fig,[
        'Each blue point evaluates every example of the original labeled evaluation split. Search/verification scores never replace these points.',
        'X is the number of MLP layers visited in numeric order. Each layer uses a BF16-plus-INT4 split. See round_details.json for best-effort selections.',
        'Y is answer-option accuracy in percent using the frozen pretrained LM head, with zero training or learned prompt parameters.',
        'Each layer becomes TWO complete narrow MLPs: y = MLP_BF16(x) + MLP_INT4(x). Their intermediate widths sum to the original width.',
        'Gate, Up and Down weights of the INT4 branch are ALL packed W4. All three matrices of the other branch remain BF16. No channels are dropped.',
        'Attention, embeddings, norms and the LM head are unchanged. Acceptance uses training-side search/verification and the original teacher reference.'])
    fig.savefig(Path(args.log_dir)/'cumulative_pruning_accuracy.png',dpi=160)
    if rounds:
        fig=Figure(figsize=(12,5));FigureCanvasAgg(fig);ax=fig.subplots()
        x=[r['round'] for r in rounds]
        ax.bar(x,[1/3]*len(x),label='MLP Up',color='tab:purple')
        ax.bar(x,[1/3]*len(x),bottom=1/3,label='MLP Gate',color='tab:green')
        ax.bar(x,[1/3]*len(x),bottom=2/3,label='MLP Down',color='tab:brown')
        ax.set(xlabel='Layer-processing round (1 = first visited MLP)',ylabel='Fraction of processed projection matrices',
               ylim=(0,1),title=f'STRIPv11 | {args.task_name.upper()} | MLP projection scope')
        ax.legend(fontsize=9,ncols=2)
        reading_guide(fig,[
            'Each bar represents the original Gate/Up/Down matrices partitioned together in one layer; the matrix-type shares are one third each.',
            'The legend identifies projection types, not precision, DEU counts, parameter bytes or compression ratio.',
            'No Q/K/V/O attention matrix is processed. Gate rows are partitioned with Up rows and matching Down columns. Each accepted layer has a BF16 branch plus an INT4 branch.',
            'Actual BF16/INT4 branch widths, matrix shapes, bytes, candidate errors and acceptance decisions are preserved in round_details.json and per-layer CSV/JSON.'])
        fig.savefig(Path(args.log_dir)/'pruning_projection_mix.png',dpi=160)
    lines=['# STRIPv11: two complete small MLPs, BF16 + INT4','',f'Model: `{args.model_name_or_path}`. Task: `{args.task_name}`.',
        '',f'Completed layers: {len(rounds)}. Latest complete-split accuracy: {points[-1]["accuracy"]:.6f}.',
        '', 'Zero training, no LoRA, no checkpoints. Attention, embeddings, normalization and LM head are unchanged. '
        'Every original intermediate channel is assigned exactly once. Each branch has its own Gate/Up/Down and their outputs are added. The INT4 branch quantizes all three matrices.',
        '', 'Packed W4 uses a reference dequantize-then-GEMM implementation. Packed storage is measured; no fused INT4 speedup is claimed. '
        'Registered model tensor bytes exclude the external teacher/calibration tensors and dequantization workspaces. '
        'If no two-branch candidate passes the quality/storage constraints, the experiment stops explicitly; it never silently changes the INT4 branch to BF16.',
        '',f'![Complete evaluation curve]({(Path(args.log_dir)/"cumulative_pruning_accuracy.png").resolve()})',
        '',f'![Processed MLP projections]({(Path(args.log_dir)/"pruning_projection_mix.png").resolve()})',
        '',f'![Planned adaptive INT4 widths]({(Path(args.log_dir)/"int4_allocation_by_layer.png").resolve()})',
        '', 'Raw data: curve_points.csv/json, round_details.json, projection_mix.csv, per-layer direction scores and calibration memberships. '
        'The model is task-specific in this initial implementation; a shared multi-task representation is not inferred from separate task runs.']
    (root/'report.md').write_text('\n'.join(lines)+'\n')


def plot_allocation(rows,budget,args):
    Path(args.log_dir).mkdir(parents=True,exist_ok=True)
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from methods.stripv6.stripv6_runtime import reading_guide
    fig=Figure(figsize=(12,7));FigureCanvasAgg(fig)
    axes=fig.subplots(2,1)
    x=[r['layer'] for r in rows]
    axes[0].bar(x,[r['int4_width'] for r in rows],label='INT4 small MLP width',color='tab:orange')
    axes[0].bar(x,[r['bf16_width'] for r in rows],bottom=[r['int4_width'] for r in rows],
                label='BF16 small MLP width',color='tab:blue')
    axes[0].set(xlabel='Original layer index (0-based)',ylabel='Intermediate channels',title='Planned adaptive two-MLP widths')
    axes[0].legend(fontsize=9)
    axes[1].plot(x,[r['priority'] for r in rows],'o-',label='Guide-only format/SVD allocation priority',color='tab:green')
    axes[1].set(xlabel='Original layer index (0-based)',ylabel='Dimensionless allocation priority')
    axes[1].legend(fontsize=9);axes[1].grid(alpha=.2)
    reading_guide(fig,[
        'Top: each layer is partitioned into an orange INT4 MLP and a blue BF16 MLP. Their widths add to the original intermediate width in that layer.',
        f'GLOBAL budget: {budget["assigned_int4_channels"]:,} INT4 channels out of {budget["total_channels"]:,} total ({100*budget["actual_fraction"]:.1f}%). Individual layers need not have the same INT4 fraction.',
        'Bottom: a scale-normalized format/SVD signal from original teacher guide inputs determines the relative allocation. No search, verification or test accuracy sets the layer budget.',
        'Initial plan. Rejected widths can shrink and transfer channels to later layers. See round_details.json for accepted widths.',
        'The global fraction counts channels, not packed bytes. Exact integer rounding preserves the total budget; the two branches stay nonempty.'])
    fig.savefig(Path(args.log_dir)/'int4_allocation_by_layer.png',dpi=160)


@torch.no_grad()
def run(model,guide_loader,eval_loader,args,logger,*,search_loader,verify_loader,evaluator=evaluate,tokenizer=None,**kwargs):
    model.eval().requires_grad_(False)
    device=next(model.parameters()).device
    if any('lora_' in name for name,_ in model.named_parameters()):raise ValueError('STRIPv11 does not use LoRA')
    base=model.backbone
    embedding=base.get_input_embeddings().weight
    if tokenizer is None:raise ValueError('STRIPv11 requires the original tokenizer for category annotation')
    vocab_size=min(len(embedding),len(tokenizer))
    catalog=token_catalog(tokenizer,vocab_size,args.stripv11_format_categories)
    format_ids=[row['token_id'] for row in catalog]
    generator=torch.Generator().manual_seed(args.seed+1100)
    reference_ids=torch.randperm(vocab_size,generator=generator)[:args.stripv11_vocab_reference_samples].tolist()
    write_json(Path(args.output_dir)/'token_categories.json',dict(categories=catalog,vocabulary_reference_ids=reference_ids,
        static_reference='sampled uniform token IDs',stopword_scope='fixed explicit list; negation excluded',
        category_union=True,static_association_is_not_causal=True))
    mlps=[name for name,module in model.named_modules()
          if name.endswith('.mlp') and all(hasattr(module,a) for a in ('up_proj','gate_proj','down_proj','act_fn'))]
    import re
    mlps.sort(key=lambda name:int(re.search(r'\.layers\.(\d+)\.',name)[1]))
    if not mlps:raise ValueError('No supported gated MLPs found')
    attention={name:(id(p),p._version) for name,p in model.named_parameters() if '.self_attn.' in name}
    def attention_check():
        current=dict(model.named_parameters())
        if any(name not in current or (id(current[name]),current[name]._version)!=identity for name,identity in attention.items()):
            raise ValueError('Attention changed in MLP-only STRIPv11')
    def measure(loader,phase,**metadata):
        score,predictions=evaluator(model,loader,device)
        if score['samples']!=len(loader.dataset):raise ValueError('Incomplete evaluation')
        log_record(logger,'evaluation',phase=phase,**metadata,**score)
        return score,predictions
    final_only=getattr(args,'stripv11_final_eval_only',False)
    intact,final_predictions=({},None) if final_only else measure(eval_loader,'baseline',processed_layers=0)
    search_base,search_ref=measure(search_loader,'search_baseline')
    verify_base,verify_ref=measure(verify_loader,'verification_baseline')
    teacher_bytes=tensor_bytes(model)
    source='test' if args.task_name in ('arcc','arce','obqa') else 'validation'
    provenance=dict(model=args.model_name_or_path,mode='stripv11',adaptation='pure_prompt',source_split=source,
                    attention_modified=False,architecture='two_complete_mlps',gate_coupling='independent_elementwise_gates',evaluation_kind='classification')
    if getattr(args,'validation_file',None):provenance['evaluation_file_sha256']=hashlib.sha256(Path(args.validation_file).read_bytes()).hexdigest()
    points=[dict(round=0,processed_layers=0,processed_matrices=0,model_tensor_bytes=teacher_bytes,**provenance,**intact)]
    rounds=[];save_progress(points,rounds,args)
    # Plan all layer budgets before changing any MLP. One original guide pass
    # captures all layers; SVD and statistics are processed/released layerwise.
    planning_records=collect_many(model,{name:model.get_submodule(name) for name in mlps},guide_loader,device,
        format_ids,args.stripv11_positions_per_example,args.stripv11_calibration_positions)
    plan_rows=[]
    for name in mlps:
        block=model.get_submodule(name)
        prior_records=planning_records.pop(name)
        u=svd(block.up_proj.weight);d=svd(block.down_proj.weight)
        prior_info=scores(block,u,d,prior_records,embedding,format_ids,reference_ids,args)
        prior_neurons=neuron_scores(block,u,d,prior_info,prior_records)
        row=dict(module=name,layer=int(re.search(r'\.layers\.(\d+)\.',name)[1]),
            original_width=block.up_proj.weight.shape[0],
            priority=prior_neurons['layer_allocation_priority'],format_supported=prior_neurons['format_supported'])
        plan_rows.append(row)
        log_record(logger,'hyperparameters',phase='global_int4_allocation_calibration',**row)
        del u,d,prior_records,prior_info,prior_neurons
    allocation,budget=allocate([row['original_width'] for row in plan_rows],[row['priority'] for row in plan_rows],
        args.stripv11_global_int4_fraction,args.stripv11_min_int4_channels,args.stripv11_group_size,
        round_target=args.stripv11_round_global_budget)
    for row,k in zip(plan_rows,allocation):
        row.update(int4_width=k,bf16_width=row['original_width']-k,int4_fraction=k/row['original_width'])
    write_json(Path(args.output_dir)/'global_int4_allocation.json',dict(**budget,layers=plan_rows,
        calibration_source='original teacher guide pool only',
        priority_definition='sum(SVD format association * format neuron magnitude) / sum(format + overall neuron magnitude)',
        acceptance_cannot_change_planned_widths=False,plan_stage="initial"))
    write_csv(Path(args.output_dir)/'global_int4_allocation.csv',plan_rows)
    if not final_only:plot_allocation(plan_rows,budget,args)
    points[0].update(applied_int4_channels=0,planned_global_int4_channels=budget['target_int4_channels'],
                     total_mlp_channels=budget['total_channels'],global_budget_fully_applied=False)
    save_progress(points,rounds,args)
    applied_int4=0
    for number,name in enumerate(mlps,1):
        original=model.get_submodule(name)
        layer=int(re.search(r'\.layers\.(\d+)\.',name)[1])
        parent_name,_,child=name.rpartition('.');parent=model.get_submodule(parent_name)
        records=collect(model,original,guide_loader,device,format_ids,args.stripv11_positions_per_example,args.stripv11_calibration_positions)
        up=svd(original.up_proj.weight);down=svd(original.down_proj.weight)
        info=scores(original,up,down,records,embedding,format_ids,reference_ids,args)
        neurons=neuron_scores(original,up,down,info,records)
        width=original.up_proj.weight.shape[0]
        remaining=plan_rows[number-1:]
        proposals=retry_plans([r['original_width'] for r in remaining],
                              [r['priority'] for r in remaining],allocation[number-1:],
                              args.stripv11_min_int4_channels,budget['allocation_unit'])
        folder=Path(args.output_dir)/f'layer_{layer:02d}';folder.mkdir(parents=True,exist_ok=True)
        rows=[]
        for kind in ('up','down'):
            selected=set(info[kind]['protected'])
            for i in range(len(info[kind]['singular'])):
                rows.append(dict(module=kind,component=i,protected=i in selected,
                    **{k:info[kind][k][i] for k in ('singular','context_all','context_format','static_format','static_reference','enrichment','stability')}))
        write_csv(folder/'direction_scores.csv',rows)
        write_csv(folder/'neuron_scores.csv',neurons['rows'])
        before=tensor_bytes(model);trials=[]
        def build(spec):
            return SplitPrecisionMLP(original,neurons['order'][:spec['int4_width']],
                group_size=args.stripv11_group_size,clip=spec['clip'])
        try:
            selected=None
            fallback=[]
            for proposal in proposals:
                count=proposal[0]
                eligible=[]
                exact=reconstruction_error(original,neurons['order'][:count],records)
                if not math.isfinite(exact) or exact>args.stripv11_reconstruction_tolerance:
                    raise ValueError(f'Two-MLP pre-quantization reconstruction failed at {name}: {exact}')
                if count!=allocation[number-1]:
                    log_record(logger,'hyperparameters',phase='width_retry',layer=layer,
                               planned_width=allocation[number-1],int4_width=count)
                for clip in args.stripv11_quant_clips:
                    spec=dict(int4_width=count,bf16_width=width-count,original_width=width,clip=clip,
                              int4_bits=4,bf16_bits=16)
                    row=dict(**spec,prequant_split_relative_squared_error=exact,logical_projection_weight_values=3*original.up_proj.weight.shape[1]*width)
                    candidate=build(spec);setattr(parent,child,candidate)
                    try:
                        size=tensor_bytes(model);row.update(model_tensor_bytes=size,bytes_saved=before-size)
                        if size>=before:row['rejected']='no_positive_byte_saving';continue
                        error=local_error(candidate,records,device);row['mlp_relative_squared_error']=error
                        if not math.isfinite(error):
                            row['rejected']='mlp_error';continue
                        result=evaluator(model,search_loader,device)
                        score=comparison(result,search_ref);row['search']=score
                        log_record(logger,'evaluation',phase='search_ratio',round=number,layer=layer,**spec,**score)
                        if not all(math.isfinite(score[k]) for k in ('accuracy','teacher_kl','loss')):
                            row['rejected']='nonfinite_search'
                            continue
                        rank=(-score['accuracy'],score['teacher_kl'],error)
                        fallback.append((rank,row,proposal))
                        if error>args.stripv11_max_mlp_error:
                            row['rejected']='mlp_error'
                        elif allowed(score,search_base,args):eligible.append((size,score['teacher_kl'],-score['accuracy'],spec,row))
                        else:row['rejected']='cumulative_search_tolerance'
                    finally:
                        trials.append(row);setattr(parent,child,original);del candidate
                for _,_,_,spec,row in sorted(eligible,key=lambda v:v[:3]):
                    candidate=build(spec);setattr(parent,child,candidate)
                    verified=comparison(evaluator(model,verify_loader,device),verify_ref)
                    row['verification']=verified
                    log_record(logger,'evaluation',phase='verification_candidate',round=number,layer=layer,**spec,**verified)
                    if allowed(verified,verify_base,args):selected=row;break
                    row['rejected']='cumulative_verification_tolerance'
                    setattr(parent,child,original);del candidate
                if selected is not None:
                    break
            passed=selected is not None
            if not passed:
                for _,row,proposal in sorted(fallback,key=lambda item:item[0]):
                    setattr(parent,child,build(row))
                    if 'verification' not in row:
                        row['verification']=comparison(evaluator(model,verify_loader,device),verify_ref)
                    if all(math.isfinite(row['verification'][k]) for k in ('accuracy','teacher_kl','loss')):
                        selected=row
                        log_record(logger,'hyperparameters',phase='best_effort',layer=layer,
                                   int4_width=row['int4_width'],clip=row['clip'],reason=row['rejected'])
                        break
                if selected is None:
                    write_json(folder/'trials.json',trials)
                    raise RuntimeError(f'No finite, storage-saving BF16+INT4 split at {name}')
            selected['passed_thresholds']=passed
            selected['selection_mode']='validated' if passed else 'best_effort'
            exact=selected['prequant_split_relative_squared_error']
            allocation[number-1:]=proposal
            assert applied_int4+sum(proposal)==budget['target_int4_channels']
            write_json(Path(args.output_dir)/'adaptive_allocation.json',
                       dict(completed_layers=number,int4_widths=allocation,
                            target_int4_channels=budget['target_int4_channels']))
            write_json(folder/'calibration.json',dict(prequant_split_relative_squared_error=exact,format_neuron_signal_supported=neurons['format_supported'],
                protected_up=info['up']['coverage'],protected_down=info['down']['coverage'],
                sample_policy='equal examples; stratified visible positions with population-restoring weights',
                samples=[{k:v for k,v in rec.items() if k not in ('x','y','format','weights')} |
                    dict(format=rec['format'].tolist(),weights=rec['weights'].tolist()) for rec in records]))
            converted=getattr(parent,child)
            d=original.up_proj.weight.shape[1]
            write_json(folder/'partition.json',dict(architecture='two_complete_mlps',
                int4_indices=converted.int4_indices,bf16_indices=converted.bf16_indices,
                int4_width=selected['int4_width'],bf16_width=selected['bf16_width'],original_width=width,
                precision_bits=dict(int4_mlp=dict(gate=4,up=4,down=4),bf16_mlp=dict(gate=16,up=16,down=16)),
                logical_projection_weight_values=3*d*width,original_projection_weight_values=3*d*width,
                int4_shapes=dict(gate=[selected['int4_width'],d],up=[selected['int4_width'],d],down=[d,selected['int4_width']]),
                bf16_shapes=dict(gate=[selected['bf16_width'],d],up=[selected['bf16_width'],d],down=[d,selected['bf16_width']]),
                packed_shapes={kind:list(getattr(converted.int4_mlp,kind+'_proj').packed.shape) for kind in ('gate','up','down')},
                prequant_split_relative_squared_error=exact))
        except BaseException:
            setattr(parent,child,original);raise
        attention_check()
        final={}
        if not final_only or number==len(mlps):
            final,final_predictions=measure(eval_loader,'pruning' if number==len(mlps) else 'round_evaluation',round=number,layer=layer)
        applied_int4+=selected['int4_width']
        points.append(dict(round=number,processed_layers=number,processed_matrices=3*number,
                           applied_int4_channels=applied_int4,planned_global_int4_channels=budget['target_int4_channels'],
                           total_mlp_channels=budget['total_channels'],global_budget_fully_applied=number==len(mlps),
                           model_tensor_bytes=tensor_bytes(model),**provenance,**final))
        rounds.append(dict(round=number,layer=layer,module=name,accepted=passed,selected=selected,
            prequant_split_reconstruction_error=exact,protected_up=info['up']['coverage'],protected_down=info['down']['coverage'],
            trials=trials,evaluation=final,projection_counts=dict(up_proj=1,gate_proj=1,down_proj=1)))
        write_json(folder/'trials.json',trials);save_progress(points,rounds,args)
        del up,down,records,info,neurons,eligible
    if applied_int4!=budget['target_int4_channels']:
        raise AssertionError('The final model does not satisfy the exact global INT4 channel budget')
    logits,targets=final_predictions
    predictions=[dict(id=i,prediction=str(p),predicted_label=str(p),reference=str(t),correct=p==t)
                 for i,(p,t) in enumerate(zip(logits.argmax(-1).tolist(),targets.tolist()))]
    metrics=dict(best_effort_layers=[r['layer'] for r in rounds if not r['accepted']],mode='stripv11',implementation_scope='MLP only; task-specific',architecture='two_complete_mlps',precision='BF16 + packed INT4',baseline=intact,selected=points[-1],
                 cumulative_pruning=points,rounds=rounds,attention_unchanged=True,optimization_steps=0,
                 checkpoint_saved=False,global_int4_allocation=budget,packed_kernel='reference_dequantize_then_gemm')
    write_json(Path(args.output_dir)/'predictions.json',dict(**points[-1],predictions=predictions))
    write_json(Path(args.output_dir)/'stripv11_metrics.json',metrics)
    return metrics
