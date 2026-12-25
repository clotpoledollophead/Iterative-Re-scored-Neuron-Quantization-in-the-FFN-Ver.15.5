"""Uniform-layer V15.5 reasoning sweep with fresh current-model importance."""
import argparse,hashlib,json,os,time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,set_seed
from methods.stripv14.evaluation import Loader,TASKS,CACHE,evaluate
from methods.stripv15_5.data import prepare
from methods.stripv15_5.scoring import decompose,original_targets
from methods.stripv15_5.runtime import Settings,compress,ALGORITHM,algorithm,restore_checkpoint,nonpersistent_buffers,choice_kl
from run_stripv15_1 import write,protected_digest,cpu_state_dict,save_checkpoint,compact_checkpoint
from methods.stripv15_5.plotting import plot_allocation
from methods.stripv14.runtime import sections

ROOT=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',default='v15_5_1bit_qwen3_4b_gpu0_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    p.add_argument('--tasks',nargs='+',choices=list(TASKS),default=list(TASKS))
    p.add_argument('--savings',nargs='+',type=float,default=[.2,.3,.4,.5])
    p.add_argument('--tokens-per-task',type=int,default=64000);p.add_argument('--selection-options',type=int,default=64)
    p.add_argument('--rank',type=int,default=128);p.add_argument('--batch',type=int,default=4)
    p.add_argument('--bits',type=int,choices=(1,2),default=1)
    p.add_argument('--rounds',type=int,default=32)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--resume',action='store_true');args=p.parse_args()
    os.chdir(ROOT);set_seed(args.seed);torch.set_num_threads(4)
    if len(set(args.tasks))!=len(args.tasks) or len(set(args.savings))!=len(args.savings):p.error('Tasks and targets must be unique')
    family='stripv15_5_1bit' if args.bits==1 else 'stripv15_5_2bit'
    summary=Path('logs/summaries')/family/'Qwen3-4B'/args.run
    summary.mkdir(parents=True,exist_ok=args.resume)
    artifacts=Path('npz_artifacts')/family/'Qwen3-4B'/args.run;artifacts.mkdir(parents=True,exist_ok=args.resume)
    report=Path('docs/reports')/(args.run+'.md')
    sources=[Path(__file__),Path('run_stripv15_1.py'),*sorted(Path('methods/stripv15_5').glob('*.py')),*sorted(Path('methods/stripv15_2').glob('*.py')),*sorted(Path('methods/stripv15_1').glob('*.py')),Path('version_record/ver15.5.md'),Path('methods/stripv15/runtime.py'),
        Path('methods/stripv15/data.py'),Path('core/lowbit.py'),Path('accel/lowbit.py'),Path('methods/stripv14/hybrid_policy.py'),
        Path('methods/stripv14/evaluation.py'),Path('methods/stripv14/calibration.py'),Path('methods/stripv14/gisp_obqa.py'),Path('methods/stripv13/stripv13_eval.py')]
    fingerprints={str(s):hashlib.sha256(s.read_bytes()).hexdigest() for s in sources}
    recovery=datetime.now().strftime('%Y%m%d_%H%M%S') if args.resume else None
    snapshot=summary/'recoveries'/recovery if args.resume else summary
    write(snapshot/'source_fingerprint.json',fingerprints)
    for source in sources:
        relative=source.relative_to(ROOT) if source.is_absolute() else source
        dest=snapshot/'source_snapshot'/relative;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(source.read_bytes())
    state=dict(version='stripv15.5',algorithm=algorithm(args.bits),bits=args.bits,model='Qwen/Qwen3-4B',run=args.run,config=vars(args),
        status='preparing',models={},scope='Main method, single calibration seed; cross-task evaluation included; research ablations are separate runs')
    if args.resume:
        state=json.loads((summary/'status.json').read_text())
        for key,value in vars(args).items():
            if key!='resume' and state['config'].get(key,2 if key=='bits' else None)!=value:raise ValueError('Resume configuration mismatch: '+key)
        write(snapshot/'previous_status.json',state)
        state.setdefault('recoveries',[]).append(dict(time=recovery,reason=state.get('error'),
            change='Resume V15.5 from committed current-student checkpoints with uniform layer counts and fresh importance measurements',
            source_fingerprint=str(snapshot/'source_fingerprint.json')))
        state.pop('error',None);state['status']='resuming'
    def persist():
        write(summary/'status.json',state)
        lines=[f'# STRIPv15.5 {args.bits}-bit dataset-conditioned reasoning experiment','',f"Status: {state['status']}",'',
            f'Backbone: Qwen/Qwen3-4B. GPU: 0. Uniform per-layer MLP INT{args.bits}/BF16 counts with current-model task/DEU importance refreshed each round. Attention and activations remain BF16.','',
            f"Current calibration task: {state.get('task','pending')}. Current whole-model saving target: {state.get('saving','pending')}.",
            f"Latest progress: {json.dumps(state.get('progress',{}))}",'',
            '## Target-task results','',
            '| Calibration task | Requested saving | Actual saving | Accuracy | Accuracy normalized | Quality diagnostic | State |',
            '| --- | --- | --- | --- | --- | --- | --- |']
        for task in args.tasks:
            for ratio in args.savings:
                row=state['models'].get(f'{task}/{ratio}',{});score=row.get('datasets',{}).get(task,{})
                lines.append(f"| {task} | {ratio:.2f} | {row.get('actual_savings','')} | {score.get('acc','')} | {score.get('acc_norm','')} | {row.get('quality_accepted','')} | {row.get('status','pending')} |")
        lines+=['','## Transfer results','','| Calibration task | Saving | Evaluation task | Accuracy | Accuracy normalized |','| --- | --- | --- | --- | --- |']
        for key,row in state['models'].items():
            for task,score in row.get('datasets',{}).items():
                if task!=row['task']:lines.append(f"| {row['task']} | {row['requested_savings']} | {task} | {score.get('acc','')} | {score.get('acc_norm','')} |")
        lines+=['','## Allocation diagnostics','','| Calibration task | Saving | Initial KL | Final KL | Fresh importance rounds | Plot |','| --- | --- | --- | --- | --- | --- |']
        for row in state['models'].values():
            figure=Path('../../npz_artifacts')/family/'Qwen3-4B'/args.run/row['task']/f"save_{row['requested_savings']:g}"/'figures/allocation.md'
            plot_link=f'[Allocation]({figure})' if row['task']=='arcc' else ''
            lines.append(f"| {row['task']} | {row['requested_savings']} | {row.get('initial_kl','')} | {row.get('final_kl','')} | {row.get('importance_refreshes','')} | {plot_link} |")
        lines+=['','## Protocol','','64,000 training-side calibration tokens per task; identical complete-question fit/selection split to V15.1; up to 64 held-out option sequences for full-student teacher KL. One deterministic answer-prediction position per fit option, preserving V15.1 calibration and score definitions. Every round recomputes complete current-student option likelihoods, margin coefficients, activation gradients and DEU relevance from the actual packed model. Frozen packed linears propagate input gradients during calibration; no parameter or scale training. Rank-128 Down SVD with 16 oversampling vectors, two power iterations, seed 0. Layer counts are uniform at each scheduled saving target and selected using exact packed bytes; only neuron identities depend on the current importance ranking within each layer. No soft bounds, penalties, global layer allocation, or post-hoc KL exchanges. Original-teacher choice KL is monitored and does not gate the increasing compression schedule. No refitting. Each target starts from fresh BF16 weights. Per-round assignments, likelihoods, gradient fingerprints, current importance arrays and source snapshots are retained.','',
          'Targets are whole-model storage savings, not selected-weight fractions. Storage includes registered channel-index buffers. Serialized checkpoint sizes are checked separately against the requested whole-model saving tolerance. Pending, failed, or incomplete entries are not results. Cross-task scores do not select masks.']
        lines+=['',f'Importance refresh rounds per target: {args.rounds}. Current-student scores are never loaded from an original-teacher importance cache. Latest committed-round checkpoints support interrupted-target recovery. Only ARC-C allocation figures are exported.']
        if args.bits==1:
            lines+=['','Quantization: one sign bit per weight; eight codes per byte; one FP32 mean-absolute-weight scale per group of 64 input weights; reconstruction levels are -scale and +scale. All-zero groups reconstruct to zero. Padding and scales are included in storage. Channel scores and selected Down-column groups are recomputed for 1-bit; no INT2 mask is reused.']
        if state.get('recoveries'):
            lines+=['','## Recovery notes','']
            for entry in state['recoveries']:lines.append(f"- {entry['time']}: {entry['change']}. Previous stop: {entry.get('reason','unspecified')}.")
        report.parent.mkdir(parents=True,exist_ok=True);report.write_text('\n'.join(lines)+'\n')
    def emit(**event):
        event['time']=time.strftime('%Y-%m-%d %H:%M:%S');print(json.dumps(event,allow_nan=False),flush=True)
        with (summary/'progress.jsonl').open('a') as f:f.write(json.dumps(event,allow_nan=False)+'\n')
        state['progress']=event;persist()
    def load():
        return AutoModelForCausalLM.from_pretrained(state['model'],cache_dir=str(CACHE),local_files_only=True,
            torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval().requires_grad_(False)
    persist()
    try:
        tokenizer=AutoTokenizer.from_pretrained(state['model'],cache_dir=str(CACHE),local_files_only=True)
        if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
        for task in args.tasks:
            if all(state['models'].get(f'{task}/{r}',{}).get('status')=='complete' for r in args.savings):continue
            state.update(task=task,saving=None,status='preparing_dataset');persist()
            guide,manifest=prepare(tokenizer,task,args.tokens_per_task,args.seed,args.selection_options)
            existing_manifest=summary/task/'data_manifest.json'
            if args.resume and existing_manifest.exists():
                previous=json.loads(existing_manifest.read_text())
                if previous!=manifest:raise ValueError('Resume calibration manifest mismatch: '+task)
            write(summary/task/'data_manifest.json',manifest)
            torch.save(dict(records=guide.records,metadata=guide.option_metadata,fit_count=guide.fit_count),artifacts/f'{task}_data.pt')
            model=None
            model=load();model.config.use_cache=False
            original_digest=protected_digest(model)
            state['model_revision']=getattr(model.config,'_commit_hash',None)
            write(summary/'original_model_config.json',model.config.to_dict())
            state['status']='svd';persist()
            factors=decompose(model,artifacts/'svd',args.rank,args.seed,emit)
            target_cache=artifacts/f'{task}_original_targets.pt'
            if args.resume and target_cache.exists():
                teacher=torch.load(target_cache,weights_only=True)
            else:
                state['status']='original_teacher_targets';persist()
                teacher=original_targets(model,guide,emit);torch.save(teacher,target_cache)
            for ratio in args.savings:
                if state['models'].get(f'{task}/{ratio}',{}).get('status')=='complete':continue
                state.update(saving=ratio,status='compressing');persist()
                run_id=f'{args.run}_{task}_save_{ratio:g}'
                dest=Path('outputs')/family/'Qwen3-4B'/task/f'save_{ratio:g}'/run_id
                dest.mkdir(parents=True,exist_ok=args.resume)
                store=artifacts/task/f'save_{ratio:g}';store.mkdir(parents=True,exist_ok=args.resume)
                checkpoint=dest/'model.pt'
                if args.resume and checkpoint.exists() and (dest/'compression.json').exists():
                    emit(event='resume_packed_checkpoint',task=task,saving=ratio)
                    compact_checkpoint(checkpoint)
                    result=json.loads((dest/'compression.json').read_text())
                    model=restore_checkpoint(checkpoint,'cuda');model.config.use_cache=False
                    row=state['models'].setdefault(f'{task}/{ratio}',dict(task=task,run=run_id,requested_savings=ratio,
                        actual_savings=result['actual_savings'],quality_accepted=result['quality_accepted'],datasets={}))
                else:
                    if model is None:model=load();model.config.use_cache=False
                    attention=[l.self_attn for l in model.model.layers];original=protected_digest(model)
                    latest=dest/'latest_round.pt'
                    def save_layer(i,detail,chosen):
                        write(dest/f'layer_{i}.json',detail)
                        np.savez_compressed(store/f'layer_{i}_membership.npz',indices=np.asarray(chosen,dtype=np.int32))
                    def save_scores(round_number,scores,metadata,scan):
                        round_root=store/f'round_{round_number:02d}';round_root.mkdir(parents=True,exist_ok=True)
                        torch.save(dict(scores=scores,metadata=metadata),round_root/'current_importance.pt')
                        np.savez_compressed(round_root/'uniform_count_selection.npz',**scan)
                        write(round_root/'measurement.json',metadata)
                    def save_round(round_number,student,record,round_state):
                        write(store/f'round_{round_number:02d}'/'commit.json',record)
                        save_checkpoint(latest,dict(state_dict=cpu_state_dict(student),model=state['model'],model_config=student.config.to_dict(),
                            algorithm=algorithm(args.bits),bits=args.bits,group_size=64,nonpersistent_buffers=nonpersistent_buffers(student),
                            source_fingerprints=fingerprints,v155_state=round_state))
                    result=compress(model,guide,factors,teacher,Settings(ratio,bits=args.bits,rounds=args.rounds),emit,save_scores,save_round,save_layer,
                        resume_checkpoint=latest if args.resume and latest.exists() else None,expected_fingerprints=fingerprints)
                    if any(l.self_attn is not a for l,a in zip(model.model.layers,attention)):raise AssertionError('Attention object changed')
                    if protected_digest(model)!=original:raise AssertionError('Non-MLP tensors changed')
                    del attention
                    if task=='arcc':plot_allocation(result,store/'figures')
                    row=dict(task=task,run=run_id,bits=args.bits,requested_savings=ratio,actual_savings=result['actual_savings'],
                        initial_kl=result['initial_kl'],final_kl=result['final_kl'],importance_refreshes=result['importance_refreshes'],
                        quality_accepted=result['quality_accepted'],status='saving_checkpoint',datasets={})
                    state['models'][f'{task}/{ratio}']=row;persist()
                    write(dest/'compression.json',result)
                    save_checkpoint(checkpoint,dict(state_dict=cpu_state_dict(model),
                        model=state['model'],model_config=model.config.to_dict(),algorithm=algorithm(args.bits),bits=args.bits,
                        group_size=64,source_fingerprints=fingerprints,nonpersistent_buffers=nonpersistent_buffers(model)))
                    # Reload the actual packed checkpoint before any official evaluation.
                    probe=guide.records[guide.fit_count][0].to('cuda')
                    with torch.no_grad():expected=model.model(input_ids=probe,use_cache=False).last_hidden_state.cpu()
                    del model;torch.cuda.empty_cache()
                    model=restore_checkpoint(checkpoint,'cuda');model.config.use_cache=False
                    with torch.no_grad():observed=model.model(input_ids=probe,use_cache=False).last_hidden_state.cpu()
                    torch.testing.assert_close(observed,expected,rtol=0,atol=0)
                    if protected_digest(model)!=original:raise AssertionError('Reload changed non-MLP tensors')
                    row['checkpoint_reload_verified']=True
                    emit(event='packed_checkpoint_reload_verified',task=task,saving=ratio)
                if protected_digest(model)!=original_digest:raise AssertionError('Reload changed original non-MLP tensors')
                if sections(model)['total_bytes']!=result['after']['total_bytes']:raise AssertionError('Reload changed registered storage')
                reloaded_kl=choice_kl(model,guide,teacher)
                if abs(reloaded_kl-result['final_kl'])>1e-7:raise AssertionError('Reload changed recorded full-student KL')
                row.update(checkpoint_reload_verified=True,reload_verification='native_runtime_buffers_v1',reloaded_kl=reloaded_kl)
                emit(event='checkpoint_integrity_verified',task=task,saving=ratio,kl=reloaded_kl)
                row['checkpoint_bytes']=checkpoint.stat().st_size
                row['serialized_savings']=1-row['checkpoint_bytes']/result['before']['total_bytes']
                row['serialized_budget_met']=ratio<=row['serialized_savings']<=ratio+.005
                if not row['serialized_budget_met']:raise ValueError('Serialized checkpoint misses storage target')
                if (dest/'latest_round.pt').exists():(dest/'latest_round.pt').unlink()
                row['status']='evaluating';state['status']='evaluating';persist()
                for evaluation_task in [task,*[t for t in TASKS if t!=task]]:
                    if evaluation_task in row['datasets']:continue
                    emit(event='evaluate_task',calibration_task=task,saving=ratio,evaluation_task=evaluation_task)
                    batch=args.batch
                    while True:
                        loader=Loader(evaluation_task,tokenizer,batch=batch);loader.collect_resources=True
                        try:
                            with torch.no_grad():score,_=evaluate(model,loader,'cuda')
                            break
                        except torch.cuda.OutOfMemoryError:
                            if batch==1:raise
                            batch=max(1,batch//2);torch.cuda.empty_cache()
                    row['datasets'][evaluation_task]=score
                    write(dest/evaluation_task/'metrics.json',score)
                    with (dest/evaluation_task/'predictions.jsonl').open('w') as f:
                        for prediction in loader.last_predictions:f.write(json.dumps(prediction)+'\n')
                    persist()
                row['status']='complete';write(dest/'metrics.json',row);persist()
                del model;model=None;torch.cuda.empty_cache()
            del teacher,guide
        state['status']='complete';persist()
    except Exception as exc:
        state.update(status='failed',error=repr(exc));persist();raise

if __name__=='__main__':main()
