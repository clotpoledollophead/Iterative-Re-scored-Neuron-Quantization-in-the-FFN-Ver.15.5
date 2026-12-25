"""V14 entry point. Fresh student per savings target; no jobs launched on import."""
import argparse,copy,gc,hashlib,json,logging,os,time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,set_seed,Qwen3Config,Qwen3ForCausalLM
from methods.stripv14.runtime import compress, CompressionSettings
from methods.stripv14.checkpoint import architecture, save_student
from methods.stripv14.data import prepare_balanced
from methods.stripv14.evaluation import TASKS, CACHE, Loader, evaluate, quality
from methods.stripv14.plots import plot
from methods.stripv14.profiling import profile


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name('.'+path.name+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');temp.replace(path)


def tag(value):return 'save_'+format(value,'.6g').replace('.','p')


def parse_args(argv=None):
    p=argparse.ArgumentParser(description='STRIPv14 whole-model budget matched structural compression')
    p.add_argument('--mode',choices=['stripv14'],default='stripv14')
    p.add_argument('--model','--model_name_or_path',dest='model')
    p.add_argument('--compression',choices=['structural','mixed_w4a16','hybrid_qkvo_w4'],default='hybrid_qkvo_w4')
    p.add_argument('--hybrid-attention-policy',choices=['protected','legacy'],default='protected')
    p.add_argument('--deu-high-energy-coverage',type=float,default=.8)
    p.add_argument('--attention-max-prune-fraction',type=float,default=.25)
    p.add_argument('--attention-extra-budget-fraction',type=float,default=.02)
    p.add_argument('--attention-max-output-error',type=float,default=.02)
    p.add_argument('--attention-max-map-kl',type=float,default=.01)
    p.add_argument('--mlp-max-quantization-error',type=float,default=.05)
    p.add_argument('--quant-group-size',type=int,default=64)
    p.add_argument('--reference-int4',action='store_true',help='Use reference dense dequantization instead of accel W4A16')
    p.add_argument('--savings',nargs='+',type=float,default=[.2,.3,.4,.5])
    p.add_argument('--run',default=None);p.add_argument('--device',default='cuda')
    p.add_argument('--resume',action='store_true',help='Skip completed targets only; incomplete targets are rebuilt')
    p.add_argument('--tasks',nargs='+',choices=list(TASKS),default=list(TASKS))
    p.add_argument('--task_name',choices=list(TASKS));p.add_argument('--batch',type=int,default=4)
    p.add_argument('--cache-dir',default=str(CACHE));p.add_argument('--seed',type=int,default=0)
    p.add_argument('--calibration-protocol',choices=['gisp','balanced','gisp_obqa'],default='gisp')
    p.add_argument('--gisp-max-tokens',type=int,default=None,help='Explicit per-task token budget override')
    p.add_argument('--gisp-total-tokens',type=int,default=512000)
    p.add_argument('--guide-size',type=int,default=16);p.add_argument('--search-size',type=int,default=64)
    p.add_argument('--verify-size',type=int,default=32);p.add_argument('--guide-length',type=int,default=256)
    p.add_argument('--probe-examples',type=int,default=64)
    p.add_argument('--max-positions',type=int,default=128);p.add_argument('--head-alignment',type=int,default=16)
    p.add_argument('--min-head-dim',type=int,default=32);p.add_argument('--min-deu-rank',type=int,default=16)
    p.add_argument('--width-alignment',type=int,default=128);p.add_argument('--min-mlp-fraction',type=float,default=.25)
    p.add_argument('--tolerance',type=float,default=.005);p.add_argument('--independent-value-dim',action='store_true',help='Compatibility flag; independent QK/VO is now the default')
    p.add_argument('--couple-score-value',action='store_true',help='Constrain QK/VO widths in joint search')
    p.add_argument('--legacy-compression',action='store_true',help='Use the previous attention-first algorithm')
    p.add_argument('--no-coupled-refinement',action='store_true')
    p.add_argument('--require-fused-attention',action='store_true')
    p.add_argument('--no-refresh',action='store_true');p.add_argument('--no-refit-down',action='store_true')
    p.add_argument('--no-temperature',action='store_true');p.add_argument('--ridge',type=float,default=1e-4)
    p.add_argument('--skip-quality-check',action='store_true');p.add_argument('--accuracy-drop',type=float,default=.01)
    p.add_argument('--kl-limit',type=float,default=.02);p.add_argument('--evaluate-baseline',action='store_true')
    p.add_argument('--baseline-history-run',default=None,help='Read existing V13 baselines only; never rerun their official datasets')
    p.add_argument('--save-checkpoint',action='store_true');p.add_argument('--no-profile',action='store_true')
    p.add_argument('--scores-only',action='store_true',help='Disable forward benchmarks and evaluation latency/memory collection')
    p.add_argument('--smoke-test',action='store_true',help='Small random Qwen3 model; no datasets or pretrained weights')
    args=p.parse_args(argv)
    if args.scores_only:args.no_profile=True
    if args.compression!='structural' and args.legacy_compression:p.error('Mixed precision and legacy structural compression are separate methods')
    if not args.smoke_test and not args.model:p.error('--model is required except with --smoke-test')
    if len(set(args.savings))!=len(args.savings) or any(not 0<=s<1 for s in args.savings):p.error('Savings must be distinct fractions in [0,1)')
    if args.task_name:args.tasks=[args.task_name]
    if len(set(args.tasks))!=len(args.tasks):p.error('Tasks must be unique')
    if args.calibration_protocol=='gisp_obqa' and args.tasks!=['obqa']:p.error('gisp_obqa is dedicated to --tasks obqa')
    if args.gisp_total_tokens<=0 or (args.gisp_max_tokens is not None and args.gisp_max_tokens<=0):p.error('GISP token budgets must be positive')
    if min(args.search_size,args.verify_size)<=0:p.error('Search and verification sizes must be positive')
    if args.batch<1:p.error('Batch must be positive')
    if args.smoke_test and args.baseline_history_run:p.error('Historical real-model baselines cannot be combined with a synthetic smoke model')
    if args.baseline_history_run and args.evaluate_baseline:p.error('Historical baseline reuse cannot be combined with baseline reevaluation')
    args.run=args.run or 'v14_'+datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S')
    if Path(args.run).name!=args.run or args.run in ('.','..'):p.error('Run must be one directory name')
    return args


def settings_for(args,savings):
    return CompressionSettings(savings=savings,tolerance=args.tolerance,min_head_dim=args.min_head_dim,
        head_alignment=args.head_alignment,min_deu_rank=args.min_deu_rank,
        couple_score_value=args.couple_score_value,joint_progressive=not args.legacy_compression,
        mixed_precision=args.compression=='mixed_w4a16',hybrid_precision=args.compression=='hybrid_qkvo_w4',
        hybrid_attention_policy=args.hybrid_attention_policy,deu_high_energy_coverage=args.deu_high_energy_coverage,
        attention_max_prune_fraction=args.attention_max_prune_fraction,attention_extra_budget_fraction=args.attention_extra_budget_fraction,
        attention_max_output_error=args.attention_max_output_error,attention_max_map_kl=args.attention_max_map_kl,
        mlp_max_quantization_error=args.mlp_max_quantization_error,quant_group_size=args.quant_group_size,quant_fused=not args.reference_int4,width_alignment=args.width_alignment,
        min_mlp_fraction=args.min_mlp_fraction,max_positions=args.max_positions,probe_examples=args.probe_examples,
        refresh_calibration=not args.no_refresh,refit_down=not args.no_refit_down,
        ridge=args.ridge,temperature=not args.no_temperature,coupled_refinement=not args.no_coupled_refinement,require_fused=args.require_fused_attention)


def export_budget(result,path,artifact):
    """Keep large membership arrays out of human-facing result tables."""
    arrays={}
    for s in result.get('source_deu_masks',[]):
        arrays[f"layer{s['layer']}_{s['projection']}_head{s['head']}"]=np.asarray(s['keep'],dtype=np.int32)
    for entry in result.get('mixed_memberships',[]):
        unit='channels' if entry['projection']=='mlp.channels' else 'rows'
        arrays[f"layer{entry['layer']}_{entry['projection']}_int4_{unit}"]=np.asarray(entry['indices'],dtype=np.int32)
    for entry in result.get('deu_projection_diagnostics',[]):
        for key in ('deu_scores','high_deu_mask','high_projection','low_projection','singular'):
            arrays[f"layer{entry['layer']}_{entry['projection']}_head{entry['head']}_{key}"]=np.asarray(entry[key])
    for entry in result.get('channel_proposal_diagnostics',[]):
        for key in ('importance','quantization_error','proposal_score'):
            arrays[f"layer{entry['layer']}_mlp_{key}"]=np.asarray(entry[key])
    for row in result['layers']:
        for key in ('retained_qk_coordinates','retained_vo_coordinates'):
            if key in row:arrays[f"layer{row['layer']}_{key}"]=np.asarray(row[key],dtype=np.int32)
        if 'action_finalists' in row:
            arrays[f"layer{row['layer']}_action_finalists"]=np.asarray([[c[k] for k in ('score_dim','value_dim','int4_channels','output_refit','teacher_response_kl','teacher_response_kl_increase','selection_score','block_error','action_quality_accepted')] for c in row['action_finalists']],dtype=np.float64)
        if 'hybrid_candidates' in row:
            arrays[f"layer{row['layer']}_hybrid_candidate_search"]=np.asarray([[c[k] for k in ('score_dim','value_dim','int4_channels','pilot_error','saved_bytes')] for c in row['hybrid_candidates']],dtype=np.float64)
        if 'joint_candidates_mixed' in row:
            arrays[f"layer{row['layer']}_mixed_candidate_search"]=np.asarray([[c[k] for k in ('qk_saved_bytes','vo_saved_bytes','mlp_saved_bytes','block_error')] for c in row['joint_candidates_mixed']],dtype=np.float64)
        if 'joint_candidates' in row:
            arrays[f"layer{row['layer']}_candidate_search"]=np.asarray([[c[k] for k in ('score_dim','value_dim','mlp_width','saved_bytes','block_error')] for c in row['joint_candidates']],dtype=np.float64)
        if 'retained_mlp_channels' in row:arrays[f"layer{row['layer']}_mlp"]=np.asarray(row['retained_mlp_channels'],dtype=np.int32)
    artifact.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(artifact/'memberships.npz',**arrays)
    readable={k:v for k,v in result.items() if k not in ('source_deu_masks','mixed_memberships','deu_projection_diagnostics','channel_proposal_diagnostics')}
    readable['layers']=[{k:v for k,v in row.items() if k not in ('retained_mlp_channels','joint_candidates','joint_candidates_mixed','hybrid_candidates','retained_qk_coordinates','retained_vo_coordinates','action_finalists')} for row in result['layers']]
    readable['membership_artifact']=str(artifact/'memberships.npz')
    write(path,readable);return readable


def evaluate_roles(model,loaders):
    return {name:evaluate(model,loader,next(model.parameters()).device) for name,loader in loaders.items()}


@torch.no_grad()
def main(argv=None):
    os.chdir(Path(__file__).resolve().parent)
    args=parse_args(argv);set_seed(args.seed);torch.set_num_threads(4)
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA unavailable; use --device cpu for CPU tests')
    model_name='synthetic-qwen3' if args.smoke_test else args.model.split('/')[-1]
    summary=Path('logs/summaries/stripv14')/model_name/args.compression/args.run
    summary.mkdir(parents=True,exist_ok=True)
    config_path=summary/'run_config.json'
    current={k:v for k,v in vars(args).items() if k!='resume'}
    source_paths=sorted(Path('methods/stripv14').glob('*.py'))+[Path('run_stripv14.py'),Path('methods/stripv13/stripv13_eval.py'),Path('methods/stripv11/stripv11_layers.py'),Path('accel/v14_w4a16.py')]
    source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    source_file=summary/'source_fingerprint.json'
    if args.resume and config_path.exists():
        if not source_file.exists() or json.loads(source_file.read_text())!=source_hashes:
            raise FileExistsError('Source changed or fingerprint missing; choose a new --run')
    if config_path.exists():
        previous=json.loads(config_path.read_text());previous.pop('resume',None)
        if previous!=current:raise FileExistsError('Existing run configuration differs; choose a new --run')
        if not args.resume:raise FileExistsError('Run already exists; choose a new --run or use --resume')
    else:
        write(config_path,vars(args));write(source_file,source_hashes)
    pending=[]
    for value in args.savings:
        existing=Path('outputs/stripv14')/model_name/tag(value)/args.compression/args.run/'metrics.json'
        if existing.exists():
            if not args.resume:raise FileExistsError(str(existing))
        else:pending.append(value)
    if args.baseline_history_run:
        from methods.stripv14.history import update
        update(summary,args.model,args.baseline_history_run);plot(summary)
    if not pending:return 0
    if args.smoke_test:
        config=Qwen3Config(vocab_size=128,hidden_size=64,intermediate_size=256,num_hidden_layers=2,
            num_attention_heads=4,num_key_value_heads=2,head_dim=16,max_position_embeddings=1024,tie_word_embeddings=True)
        config._attn_implementation='sdpa'
        reference=Qwen3ForCausalLM(config).bfloat16().to(device).eval().requires_grad_(False)
        guide=[dict(input_ids=torch.randint(1,128,(1,16)),attention_mask=torch.ones((1,16),dtype=torch.long)) for _ in range(2)]
        tokenizer=None;teacher=None
        def load():return copy.deepcopy(reference)
    else:
        tokenizer=AutoTokenizer.from_pretrained(args.model,cache_dir=args.cache_dir,local_files_only=True)
        if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
        tokenizer.padding_side='left'
        if args.calibration_protocol=='gisp':
            from methods.stripv14.gisp_data import prepare as prepare_all_gisp
            guide,search,verify,manifest=prepare_all_gisp(tokenizer,args.tasks,total_tokens=args.gisp_total_tokens,
                max_tokens_per_task=args.gisp_max_tokens,seed=args.seed,search_size=args.search_size,verify_size=args.verify_size,batch=args.batch,
                artifact_dir=Path('npz_artifacts/stripv14')/model_name/args.compression/args.run/'calibration')
        elif args.calibration_protocol=='gisp_obqa':
            from methods.stripv14.gisp_obqa import prepare as prepare_gisp
            guide,search,verify,manifest=prepare_gisp(tokenizer,max_tokens=args.gisp_max_tokens or 512000//7,seed=args.seed,
                search_size=args.search_size,verify_size=args.verify_size,batch=args.batch,
                artifact_dir=Path('npz_artifacts/stripv14')/model_name/args.compression/args.run/'calibration')
        else:
            guide,search,verify,manifest=prepare_balanced(tokenizer,args.tasks,seed=args.seed,guide_size=args.guide_size,
                search_size=args.search_size,verify_size=args.verify_size,max_length=args.guide_length,batch=args.batch)
        if args.scores_only:
            for loader in [*search.values(),*verify.values()]:loader.collect_resources=False
        write(summary/'data_manifest.json',manifest)
        def load():
            return AutoModelForCausalLM.from_pretrained(args.model,cache_dir=args.cache_dir,local_files_only=True,
                torch_dtype=torch.bfloat16,attn_implementation='sdpa').to(device).eval().requires_grad_(False)
        teacher=None
        if not args.skip_quality_check or args.evaluate_baseline:
            original=load();original.config.use_cache=False
            if not args.skip_quality_check:
                teacher=dict(search=evaluate_roles(original,search),verify=evaluate_roles(original,verify))
                write(summary/'teacher_training_metrics.json',
                    {role:{name:result[0] for name,result in data.items()} for role,data in teacher.items()})
            if args.evaluate_baseline:
                from methods.stripv14.runtime import sections
                original_sections=sections(original)
                baseline=dict(version='stripv14',model=args.model,method=args.compression,run=args.run,quality_accepted=True,
                    budget=dict(requested_savings=0.,actual_savings=0.,before=original_sections,after=original_sections,layers=[]),datasets={})
                for name in args.tasks:
                    loader=Loader(name,tokenizer,batch=args.batch);loader.collect_resources=not args.scores_only;score,_=evaluate(original,loader,device)
                    write(summary/'baselinebf16'/name/'metrics.json',score)
                    baseline['datasets'][name]=score
                if not args.no_profile:
                    tokens=torch.cat([row['input_ids'][0].cpu() for row in guide])
                    baseline['forward_profile']=profile(original,tokens)
                write(summary/tag(0.)/'metrics.json',baseline);plot(summary)
            del original;gc.collect()
            if device.type=='cuda':torch.cuda.empty_cache()
    for savings in pending:
        target_tag=tag(savings)
        out=Path('outputs/stripv14')/model_name/target_tag/args.compression/args.run
        logs=Path('logs/stripv14')/model_name/target_tag/args.compression/args.run
        if (out/'metrics.json').exists():raise FileExistsError(f'Completed result already exists: {out}; use a new --run')
        out.mkdir(parents=True,exist_ok=True);logs.mkdir(parents=True,exist_ok=True)
        logger=logging.getLogger('stripv14');logger.handlers.clear();logger.setLevel(logging.INFO)
        handler=logging.FileHandler(logs/'experiment.log');logger.addHandler(handler)
        def progress(event):
            text=json.dumps(event,indent=2,ensure_ascii=False);logger.info(text);print(text,flush=True)
        model=load();model.config.use_cache=False
        settings=settings_for(args,savings)
        if args.smoke_test:
            settings.head_alignment=4;settings.min_head_dim=4;settings.min_deu_rank=2
            settings.width_alignment=8;settings.max_positions=16;settings.refresh_calibration=False
        progress(dict(event='start',version='stripv14',model=model_name,target_savings=savings))
        if getattr(guide,'gisp_all_options',False):guide.progress=progress
        result=compress(model,guide,settings,tokenizer=tokenizer,progress=progress)
        artifact=Path('npz_artifacts/stripv14')/model_name/target_tag/args.compression/args.run
        budget=export_budget(result,out/'budget.json',artifact)
        from methods.stripv14.layer_plots import plot_layer_dimensions
        plot_layer_dimensions(budget,summary/target_tag)
        write(out/'architecture.json',architecture(model));write(out/'run_config.json',vars(args))
        heldout=None
        if teacher is not None:
            heldout={role:quality(evaluate_roles(model,loaders),teacher[role],args.accuracy_drop,args.kl_limit)
                     for role,loaders in [('search',search),('verify',verify)]}
            write(out/'heldout_quality.json',heldout)
        accepted=result['quality_accepted'] and (heldout is not None and all(r['accepted'] for r in heldout.values()))
        metrics=dict(version='stripv14',model=args.model or model_name,run=args.run,method=args.compression,
            budget=budget,quality_accepted=accepted,quality_verified=heldout is not None,
            heldout_quality=heldout,synthetic_smoke=args.smoke_test,scores_only=args.scores_only,datasets={})
        if not args.no_profile:
            gc.collect()
            if device.type=='cuda':torch.cuda.empty_cache()
            tokens=torch.cat([row['input_ids'][0].cpu() for row in guide])
            profiling=profile(model,tokens,shapes=((1,16),) if args.smoke_test else ((1,128),(1,512),(4,128)),
                warmup=1 if args.smoke_test else 3,repeats=2 if args.smoke_test else 9,
                decode_context=8 if args.smoke_test else 128)
            write(out/'forward_profile.json',profiling);metrics['forward_profile']=profiling
        if not args.smoke_test:
            for name in args.tasks:
                loader=Loader(name,tokenizer,batch=args.batch);loader.collect_resources=not args.scores_only;score,_=evaluate(model,loader,device)
                metrics['datasets'][name]=score
                folder=out/name;folder.mkdir(exist_ok=True)
                with (folder/'predictions.jsonl').open('w') as f:
                    for row in loader.last_predictions:f.write(json.dumps(row,ensure_ascii=False)+'\n')
                write(folder/'metrics.json',score)
                metrics['evaluation_complete']=False
                write(summary/target_tag/'metrics.json',metrics)
                plot(summary)
        metrics['attention_backends']={str(i):dict(l.self_attn.backend_counts) for i,l in enumerate(model.model.layers) if hasattr(l.self_attn,'backend_counts')}
        if args.save_checkpoint:
            save_student(model,out/'checkpoint')
            if tokenizer is not None:tokenizer.save_pretrained(out/'checkpoint')
        metrics['evaluation_complete']=True
        write(out/'metrics.json',metrics);write(logs/'metrics.json',metrics)
        write(summary/target_tag/'metrics.json',metrics);plot(summary)
        progress(dict(event='complete',savings=savings,actual_savings=budget['actual_savings'],
            bytes=budget['after']['total_bytes'],quality_accepted=accepted,output=str(out)))
        handler.close();logger.removeHandler(handler);del model;gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
    return 0

if __name__=='__main__':main()
