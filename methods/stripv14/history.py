"""Read-only historical baselines. Never executes a model or substitutes incompatible scores."""
import csv,json,hashlib
from pathlib import Path
from datetime import datetime,timezone
from matplotlib.figure import Figure

TASKS='arcc arce boolq hellaswag obqa piqa siqa winogrande'.split()
METHODS=['baselinebf16','baseline8bit','baseline4bit','ratio_0.5']
LABELS=dict(baselinebf16='BF16',baseline8bit='INT8',baseline4bit='INT4',**{'ratio_0.5':'V13 MLP mixed 50%'})


def load(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return None


def collect(model,history_run=None):
    """Prefer GISP V13 results; retain old letter-score records as storage-only controls."""
    name=model.split('/')[-1];rows=[];known={}
    for method in METHODS:
        for path in sorted(Path('outputs/stripv13',name).glob(f'*/{method}/*/metrics.json')):
            d=load(path)
            if d and (history_run is None or d.get('run')==history_run):
                size=d.get('model_tensor_bytes',d.get('registered_model_tensor_bytes'))
                if size is not None:known[(method,d.get('run'))]=size
    for method in METHODS:
        for task in TASKS:
            candidates=[]
            for path in sorted(Path('outputs/stripv13',name,task,method).glob('*/metrics.json')):
                d=load(path)
                if d and d.get('samples',0)>0 and (history_run is None or d.get('run')==history_run):
                    candidates.append((path,d,'v13_gisp'))
            if candidates:path,d,kind=candidates[-1]
            else:
                path=Path('outputs/baselines')/method/name/task/'metrics.json';d=load(path);kind='legacy_answer_letter'
                if not d or d.get('samples',0)<1:
                    rows.append(dict(model=name,method=method,label=LABELS[method],dataset=task,available=False));continue
            size=d.get('model_tensor_bytes',d.get('registered_model_tensor_bytes',known.get((method,d.get('run')))))
            protocol=d.get('evaluation_protocol','legacy next-token answer-label scoring')
            valid=kind=='v13_gisp' and protocol.startswith('GISP local lm-eval') and task!='siqa'
            reason=('Prior SIQA used literal answer placeholders' if kind=='v13_gisp' and task=='siqa' else
                    'Prior evaluation used answer letters instead of GISP continuation scoring' if kind!='v13_gisp' else
                    'Same task construction; confirm request hash and batching against the new result')
            rows.append(dict(model=name,method=method,label=LABELS[method],dataset=task,available=True,
                source=str(path),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_run=d.get('run'),
                source_kind=kind,evaluation_protocol=protocol,accuracy_raw=d.get('accuracy'),
                accuracy=d.get('accuracy') if valid else None,accuracy_comparable=valid,comparison_note=reason,
                model_tensor_bytes=size,storage_comparable=size is not None,
                evaluation_ms_per_example=d.get('evaluation_ms_per_example'),
                peak_cuda_allocated_bytes=d.get('peak_cuda_allocated_bytes'),
                peak_cuda_reserved_bytes=d.get('peak_cuda_reserved_bytes'),
                samples=d.get('samples'),evaluation_batch_size=d.get('evaluation_batch_size',d.get('batch_size')),
                request_sha256=d.get('request_sha256'),latency_condition_match=False,
                timing_scope=d.get('timing_scope','legacy evaluation loop'),
                timing_note='Historical concurrency/warmup/compilation differ; absolute observations, not controlled speedup'))
    original=next((r['model_tensor_bytes'] for r in rows if r.get('available') and r['method']=='baselinebf16' and r.get('model_tensor_bytes')),None)
    forward=[]
    if name=='Qwen3-4B':
        for path in sorted(Path('logs/summaries/stripv13/attention_latency').glob('*/benchmark.json')):
            d=load(path)
            if not d:continue
            for r in d.get('measurements',[]):
                if r['attention_pruned']:continue
                forward.append(dict(method='v13_mixed50_'+r['backend'],label='V13 pilot '+r['backend'],kind='prefill',
                    batch=r['batch'],sequence_length=r['sequence_length'],median_forward_ms=r['latency_ms'],
                    model_tensor_bytes=r['model_tensor_bytes'],source=str(path),
                    conditions='Historical pilot; rank-32 MLP selection; GPU0 other workers paused',latency_condition_match=False))
    return dict(version='stripv14_historical_baselines_v1',model=name,history_run=history_run,
        imported_at=datetime.now(timezone.utc).isoformat(),baselines_reexecuted=False,
        original_model_tensor_bytes=original,baselines=rows,forward_profiles=forward)


def update(root,model,history_run=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);result=collect(model,history_run)
    tmp=root/'.historical_baselines.json.tmp';tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(root/'historical_baselines.json')
    fields=list(dict.fromkeys(k for row in result['baselines'] for k in row))
    with (root/'historical_baselines.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(result['baselines'])
    return result


def plot_comparisons(root,runs,history):
    root=Path(root);rows=history['baselines'];baseline_total=history.get('original_model_tensor_bytes')
    if runs:baseline_total=runs[0]['budget']['before']['total_bytes']
    pairs=[]
    for result in runs:
        for task,score in result.get('datasets',{}).items():
            for baseline in rows:
                if baseline['dataset']!=task or not baseline.get('available'):continue
                match=(baseline.get('accuracy_comparable') and score.get('request_sha256')==baseline.get('request_sha256')
                       and score.get('samples')==baseline.get('samples') and score.get('evaluation_batch_size')==baseline.get('evaluation_batch_size'))
                size=baseline.get('model_tensor_bytes');vsize=result['budget']['after']['total_bytes']
                pairs.append(dict(model=history['model'],dataset=task,target=result['budget']['requested_savings'],
                    actual_savings=result['budget']['actual_savings'],baseline=baseline['method'],
                    accuracy_delta_pp=100*(score['accuracy']-baseline['accuracy']) if baseline.get('accuracy_comparable') else '',
                    request_and_batch_match=bool(match),latency_conditions_match=False,
                    historical_latency_ms=baseline.get('evaluation_ms_per_example'),v14_latency_ms=score['evaluation_ms_per_example'],
                    observed_latency_delta_ms=score['evaluation_ms_per_example']-baseline['evaluation_ms_per_example'] if match else '',
                    model_storage_delta_bytes=vsize-size if size is not None else '',
                    baseline_source=baseline['source'],note=baseline['timing_note']))
    if pairs:
        with (root/'vs_historical_baselines.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
    else:
        (root/'vs_historical_baselines.csv').write_text('model,dataset,target,baseline,request_and_batch_match,latency_conditions_match\n')
    for metric,filename,label in [('accuracy','accuracy_comparison','Accuracy (%)'),
                                  ('latency','latency_comparison','Likelihood latency (ms/example)'),
                                  ('memory','memory_comparison','Model tensor storage (GiB)')]:
        fig=Figure(figsize=(18,10));axes=fig.subplots(2,4).flatten()
        for ax,task in zip(axes,TASKS):
            current=[]
            for r in runs:
                s=r.get('datasets',{}).get(task)
                if metric=='memory':v=r['budget']['after']['total_bytes']/2**30
                elif s is None:continue
                elif metric=='accuracy':v=100*s['accuracy']
                else:v=s['evaluation_ms_per_example']
                current.append((100*r['budget']['actual_savings'],v))
            if current:
                current.sort();ax.plot(*zip(*current),'o-',color='#377eb8',label='V14 '+(runs[0].get('method','structural') if runs else 'structural'))
            markers=['s','^','D','P'];colors=['#222222','#ff7f00','#4daf4a','#984ea3']
            for method,marker,color in zip(METHODS,markers,colors):
                old=next((r for r in rows if r['method']==method and r['dataset']==task and r.get('available')),None)
                if old is None or not old.get('model_tensor_bytes') or not baseline_total:continue
                x=100*(1-old['model_tensor_bytes']/baseline_total)
                if metric=='accuracy':
                    if not old.get('accuracy_comparable'):continue
                    y=100*old['accuracy']
                elif metric=='latency':
                    if not old.get('accuracy_comparable') or old.get('evaluation_ms_per_example') is None:continue
                    y=old['evaluation_ms_per_example']
                else:y=old['model_tensor_bytes']/2**30
                ax.scatter([x],[y],marker=marker,s=65,color=color,label=LABELS[method]+' (history)')
            ax.set_title(task.upper()+(' | corrected V14 prompt' if task=='siqa' else ''))
            ax.set(xlabel='Actual whole-model weight savings (%)',ylabel=label);ax.grid(alpha=.2)
        handles,labels=[],[]
        for ax in axes:
            h,l=ax.get_legend_handles_labels()
            for hh,ll in zip(h,l):
                if ll not in labels:handles.append(hh);labels.append(ll)
        if handles:fig.legend(handles,labels,loc='upper center',ncol=min(len(handles),5))
        suffix='Historical timing conditions differ; no isolated speedup claim' if metric=='latency' else 'Incompatible historical accuracy protocols omitted; available weight storage retained'
        fig.suptitle('STRIPv14 | '+history['model']+' | '+suffix,y=.93,fontsize=11)
        fig.tight_layout(rect=(0,0,1,.9));fig.savefig(root/(filename+'.png'),dpi=160)
    if history.get('forward_profiles') and any(r.get('forward_profile') for r in runs):
        fig=Figure(figsize=(12,6));ax=fig.subplots()
        keys=sorted({(r['batch'],r['sequence_length']) for r in history['forward_profiles']})
        for batch,seq in keys:
            values=[]
            for r in runs:
                for m in r.get('forward_profile',{}).get('measurements',[]):
                    if m['kind']=='prefill' and m['batch']==batch and m['sequence_length']==seq:
                        values.append((100*r['budget']['actual_savings'],m['median_forward_ms']))
            if values:values.sort();ax.plot(*zip(*values),'o-',label=f'V14 B={batch}, T={seq}')
            for old in history['forward_profiles']:
                if (old['batch'],old['sequence_length'])!=(batch,seq):continue
                ax.scatter([100*(1-old['model_tensor_bytes']/baseline_total)],[old['median_forward_ms']],marker='x',
                    label=old['label']+f' B={batch},T={seq}')
        ax.set(xlabel='Actual whole-model weight savings (%)',ylabel='Warm forward median (ms)',title='Historical pilot reference | Timing conditions differ')
        ax.grid(alpha=.2);ax.legend(fontsize=7);fig.tight_layout();fig.savefig(root/'forward_vs_historical_pilot.png',dpi=160)
