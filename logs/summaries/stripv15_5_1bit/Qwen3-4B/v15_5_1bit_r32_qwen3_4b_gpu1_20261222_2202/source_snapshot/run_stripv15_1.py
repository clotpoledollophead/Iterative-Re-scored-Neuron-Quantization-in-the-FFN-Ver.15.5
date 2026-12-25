"""Dataset-specific V15.1 reasoning sweep with live English reports."""
import argparse,ast,hashlib,json,os,time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,set_seed
from methods.stripv14.evaluation import Loader,TASKS,CACHE,evaluate
from methods.stripv15_1.data import prepare
from methods.stripv15_1.deu import decompose,teacher_statistics
from methods.stripv15_1.runtime import Settings,compress,ALGORITHM,algorithm,restore_checkpoint

ROOT=Path(__file__).resolve().parent
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False,default=str)+'\n');temp.replace(path)

def protected_digest(model):
    h=hashlib.sha256()
    for name,tensor in model.state_dict().items():
        if '.mlp.' in name:continue
        if tensor.is_floating_point() and tensor.dtype!=torch.bfloat16:raise AssertionError('Non-MLP tensor is not BF16')
        h.update(name.encode());h.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def cpu_state_dict(model):
    # Keep tied embedding / LM-head storage tied after transfer to CPU.
    memo={};state={}
    for name,tensor in model.state_dict().items():
        key=(tensor.data_ptr(),tuple(tensor.shape),tuple(tensor.stride()))
        if key not in memo:memo[key]=tensor.detach().cpu()
        state[name]=memo[key]
    return state

def save_checkpoint(path,payload):
    """Channel-index buffers already encode membership; store it only once."""
    path=Path(path);payload=dict(payload)
    payload.pop('memberships',None)
    payload['checkpoint_format']=2
    temp=path.with_suffix('.repack.tmp')
    torch.save(payload,temp);temp.replace(path)

def compact_checkpoint(path):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    if 'memberships' in saved:
        for row in saved['memberships']:
            if row['indices']:
                stored=saved['state_dict'][f"model.layers.{row['layer']}.mlp.selected_indices"]
                if stored.tolist()!=sorted(row['indices']):raise ValueError('Checkpoint membership copies disagree')
        save_checkpoint(path,saved)

def validate_teacher_source(run,args):
    root=Path('logs/summaries/stripv15_1/Qwen3-4B')/run
    state=json.loads((root/'status.json').read_text())
    if state['model']!='Qwen/Qwen3-4B':raise ValueError('Teacher backbone mismatch')
    for key in ('tokens_per_task','selection_options','rank','seed'):
        if state['config'][key]!=getattr(args,key):raise ValueError('Teacher configuration mismatch: '+key)
    # Quantization changes channel scoring, but these original-teacher functions
    # must match the source run exactly before its statistics can be reused.
    for file,names in [('deu.py',('decompose','likelihood','teacher_statistics')),
                       ('data.py',('positions','split','prepare'))]:
        old=root/'source_snapshot/methods/stripv15_1'/file
        new=Path('methods/stripv15_1')/file
        def definitions(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}
        a,b=definitions(old),definitions(new)
        if any(a[name]!=b[name] for name in names):raise ValueError('Teacher extraction code changed: '+file)
    return root,Path('npz_artifacts/stripv15_1/Qwen3-4B')/run

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',default='v15_1_qwen3_4b_gpu1_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    p.add_argument('--tasks',nargs='+',choices=list(TASKS),default=list(TASKS))
    p.add_argument('--savings',nargs='+',type=float,default=[.2,.3,.4,.5])
    p.add_argument('--tokens-per-task',type=int,default=64000);p.add_argument('--selection-options',type=int,default=64)
    p.add_argument('--rank',type=int,default=128);p.add_argument('--batch',type=int,default=4)
    p.add_argument('--bits',type=int,choices=(1,2),default=2)
    p.add_argument('--teacher-run',help='Reuse validated, bit-independent original-teacher statistics from an INT2 V15.1 run')
    p.add_argument('--seed',type=int,default=0);p.add_argument('--resume',action='store_true');args=p.parse_args()
    os.chdir(ROOT);set_seed(args.seed);torch.set_num_threads(4)
    if len(set(args.tasks))!=len(args.tasks) or len(set(args.savings))!=len(args.savings):p.error('Tasks and targets must be unique')
    family='stripv15_1' if args.bits==2 else 'stripv15_1_1bit'
    summary=Path('logs/summaries')/family/'Qwen3-4B'/args.run
    summary.mkdir(parents=True,exist_ok=args.resume)
    artifacts=Path('npz_artifacts')/family/'Qwen3-4B'/args.run;artifacts.mkdir(parents=True,exist_ok=args.resume)
    report=Path('docs/reports')/(args.run+'.md')
    sources=[Path(__file__),*sorted(Path('methods/stripv15_1').glob('*.py')),Path('methods/stripv15/runtime.py'),
        Path('methods/stripv15/data.py'),Path('core/lowbit.py'),Path('accel/lowbit.py'),Path('methods/stripv14/hybrid_policy.py'),
        Path('methods/stripv14/evaluation.py'),Path('methods/stripv14/calibration.py'),Path('methods/stripv14/gisp_obqa.py'),Path('methods/stripv13/stripv13_eval.py')]
    fingerprints={str(s):hashlib.sha256(s.read_bytes()).hexdigest() for s in sources}
    recovery=datetime.now().strftime('%Y%m%d_%H%M%S') if args.resume else None
    snapshot=summary/'recoveries'/recovery if args.resume else summary
    write(snapshot/'source_fingerprint.json',fingerprints)
    for source in sources:
        relative=source.relative_to(ROOT) if source.is_absolute() else source
        dest=snapshot/'source_snapshot'/relative;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(source.read_bytes())
    state=dict(version='stripv15.1',algorithm=algorithm(args.bits),bits=args.bits,model='Qwen/Qwen3-4B',run=args.run,config=vars(args),
        status='preparing',models={},scope='Main method, single calibration seed; cross-task evaluation included; research ablations are separate runs')
    if args.resume:
        state=json.loads((summary/'status.json').read_text())
        for key,value in vars(args).items():
            if key!='resume' and state['config'].get(key,2 if key=='bits' else None)!=value:raise ValueError('Resume configuration mismatch: '+key)
        write(snapshot/'previous_status.json',state)
        state.setdefault('recoveries',[]).append(dict(time=recovery,reason=state.get('error'),
            change='Remove duplicated checkpoint membership metadata; resume completed weights and preserve evaluated results',
            source_fingerprint=str(snapshot/'source_fingerprint.json')))
        state.pop('error',None);state['status']='resuming'
    def persist():
        write(summary/'status.json',state)
        lines=[f'# STRIPv15.1 {args.bits}-bit dataset-conditioned reasoning experiment','',f"Status: {state['status']}",'',
            f'Backbone: Qwen/Qwen3-4B. GPU: 1. Dataset-specific DEU-guided MLP INT{args.bits}/BF16 allocation. Attention and activations remain BF16.','',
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
        lines+=['','## Protocol','','64,000 training-side calibration tokens per task; complete questions split before fitting; up to 64 held-out option sequences for teacher KL. Rank-128 randomized Down SVD with 16 oversampling vectors, two power iterations, and seed 0. Lambda=1 and mu=1. One deterministic answer-prediction position per fit option. Shared original-teacher DEU statistics across the four targets; each target starts from fresh BF16 weights. Full packed checkpoints, memberships, candidate scores and source snapshots are retained.','',
          'Storage includes registered channel-index buffers. Serialized checkpoint sizes are checked separately against the requested whole-model saving tolerance. Pending, failed, or incomplete entries are not results. Cross-task scores do not select masks.']
        if args.bits==1:
            lines+=['','Quantization: one sign bit per weight; eight codes per byte; one FP32 mean-absolute-weight scale per group of 64 input weights; reconstruction levels are -scale and +scale. All-zero groups reconstruct to zero. Padding and scales are included in storage. Channel scores and selected Down-column groups are recomputed for 1-bit; no INT2 mask is reused.']
        if args.teacher_run:lines+=['',f'Original-teacher statistics source: `{args.teacher_run}`. Reuse requires matching calibration manifests, settings, and teacher-extraction function definitions.']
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
        shared_source,shared_artifacts=validate_teacher_source(args.teacher_run,args) if args.teacher_run else (None,None)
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
            cached_teacher=artifacts/f'{task}_teacher.pt'
            factor_root=artifacts/'svd'
            reuse=args.resume and cached_teacher.exists()
            if args.teacher_run:
                reference=json.loads((shared_source/task/'data_manifest.json').read_text())
                if reference!=manifest:raise ValueError('Shared-teacher calibration manifest mismatch: '+task)
                original_data=torch.load(shared_artifacts/f'{task}_data.pt',weights_only=True)
                if original_data['metadata']!=guide.option_metadata or original_data['fit_count']!=guide.fit_count:
                    raise ValueError('Shared-teacher question ordering mismatch: '+task)
                if len(original_data['records'])!=len(guide.records) or any(
                    pa!=pb or not torch.equal(ia,ib) or not torch.equal(la,lb)
                    for (ia,la,pa),(ib,lb,pb) in zip(original_data['records'],guide.records)):
                    raise ValueError('Shared-teacher token tensors mismatch: '+task)
                del original_data
                cached_teacher=shared_artifacts/f'{task}_teacher.pt';factor_root=shared_artifacts/'svd'
                if not cached_teacher.exists():raise ValueError('Missing shared-teacher statistics: '+task)
                reuse=True
                write(summary/task/'teacher_provenance.json',dict(source_run=args.teacher_run,
                    cache=str(cached_teacher),cache_sha256=hashlib.sha256(cached_teacher.read_bytes()).hexdigest(),
                    calibration_split_sha256=manifest['split']['split_sha256'],original_teacher_only=True))
            if reuse:
                cached=torch.load(cached_teacher,weights_only=True);statistics=cached['statistics'];teacher=cached['teacher'];del cached
                factors=[factor_root/f'layer_{i}.pt' for i in range(len(statistics))]
                if not all(f.exists() for f in factors):raise ValueError('Missing cached SVD factors')
                emit(event='reuse_original_teacher',task=task)
            else:
                model=load();model.config.use_cache=False
                state['status']='svd';factors=decompose(model,artifacts/'svd',args.rank,args.seed,emit)
                state['status']='original_teacher_statistics';persist()
                statistics,teacher=teacher_statistics(model,guide,factors,emit)
                torch.save(dict(statistics=statistics,teacher=teacher),cached_teacher)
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
                    def save_layer(i,diagnostics,detail,chosen):
                        np.savez_compressed(store/f'layer_{i}.npz',indices=np.asarray(chosen,dtype=np.int32),
                            **{k:v.numpy() for k,v in diagnostics.items()})
                        write(dest/f'layer_{i}.json',detail)
                    result=compress(model,guide,factors,statistics,teacher,Settings(ratio,bits=args.bits),emit,save_layer)
                    if any(l.self_attn is not a for l,a in zip(model.model.layers,attention)):raise AssertionError('Attention object changed')
                    if protected_digest(model)!=original:raise AssertionError('Non-MLP tensors changed')
                    del attention
                    row=dict(task=task,run=run_id,bits=args.bits,requested_savings=ratio,actual_savings=result['actual_savings'],
                        quality_accepted=result['quality_accepted'],status='saving_checkpoint',datasets={})
                    state['models'][f'{task}/{ratio}']=row;persist()
                    write(dest/'compression.json',result)
                    save_checkpoint(checkpoint,dict(state_dict=cpu_state_dict(model),
                        model=state['model'],model_config=model.config.to_dict(),algorithm=algorithm(args.bits),bits=args.bits,
                        group_size=64,source_fingerprints=fingerprints))
                row['checkpoint_bytes']=checkpoint.stat().st_size
                row['serialized_savings']=1-row['checkpoint_bytes']/result['before']['total_bytes']
                row['serialized_budget_met']=ratio<=row['serialized_savings']<=ratio+.005
                if not row['serialized_budget_met']:raise ValueError('Serialized checkpoint misses storage target')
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
            del statistics,teacher,guide
        state['status']='complete';persist()
    except Exception as exc:
        state.update(status='failed',error=repr(exc));persist();raise

if __name__=='__main__':main()
