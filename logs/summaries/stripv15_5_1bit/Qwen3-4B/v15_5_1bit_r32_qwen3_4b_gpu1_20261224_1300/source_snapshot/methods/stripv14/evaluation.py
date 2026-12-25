"""Independent V14 GISP tasks, including corrected SIQA choice rendering."""
import hashlib,json,re
import torch
from methods.stripv13.stripv13_eval import TASKS, CACHE, HARNESS, evaluate as likelihood_evaluate
_CACHE={}
_CONFIG_PATHS={}


def siqa_choices(doc):return [str(doc[k]) for k in ('answerA','answerB','answerC')]


def task_for(name):
    if name not in _CACHE:
        from lm_eval.tasks import TaskManager
        from lm_eval.api.task import ConfigurableTask
        from lm_eval import utils
        manager=TaskManager();_CONFIG_PATHS[name]=manager.task_index[TASKS[name]]['yaml_path'];config=utils.load_yaml_config(_CONFIG_PATHS[name])
        config['dataset_kwargs']=dict(cache_dir=str(CACHE/'gisp_datasets'))
        if name=='siqa':config['doc_to_choice']=siqa_choices
        task=ConfigurableTask(config=config);task.set_config('num_fewshot',0);_CACHE[name]=task
    return _CACHE[name]


class Loader:
    def __init__(self,name,tokenizer,docs=None,batch=1):
        self.name=name;self.tokenizer=tokenizer;self.batch_size=batch;self.task=task_for(name)
        self.dataset=docs if docs is not None else (self.task.test_docs() if self.task.has_test_docs() else self.task.validation_docs())
        self.role='eval' if docs is None else 'provided_subset'
        self.split=('test' if self.task.has_test_docs() else 'validation') if docs is None else 'provided subset'
        self.accel=False;self.calls=0


def gold_index(task,doc):
    value=task.doc_to_text(doc) if task.multiple_input else task.doc_to_target(doc)
    choices=task.doc_to_choice(doc)
    if isinstance(value,str):value=choices.index(value) if value in choices else int(value)
    value=int(value)
    if not 0<=value<len(choices):raise ValueError('Answer index outside rendered choices')
    return value


def validate_document(name,task,doc):
    choices=task.doc_to_choice(doc)
    if not isinstance(choices,(list,tuple)) or len(choices)<2:raise ValueError(name+': invalid choices')
    if any(not isinstance(c,str) or not c or '{{' in c or '}}' in c for c in choices):raise ValueError(name+': unrendered/empty answer choice')
    gold=gold_index(task,doc)
    if name=='boolq' and (not doc.get('passage') or str(doc['passage']) not in task.doc_to_text(doc)):raise ValueError('BoolQ passage missing')
    if name=='siqa' and list(choices)!=siqa_choices(doc):raise ValueError('SIQA choices are not actual answer text')
    return gold


def evaluate(model,loader,device):
    for doc in loader.dataset:validate_document(loader.name,loader.task,doc)
    score,pred=likelihood_evaluate(model,loader,device)
    if score['samples']!=len(loader.dataset):raise ValueError('Incomplete dataset evaluation')
    from pathlib import Path
    yaml_path=Path(_CONFIG_PATHS[loader.name])
    score.update(dataset_split=loader.split,dataset_fingerprint=getattr(loader.dataset,'_fingerprint',None),
        source_task_yaml=str(yaml_path),source_task_yaml_sha256=hashlib.sha256(yaml_path.read_bytes()).hexdigest(),
        available_metrics=[k for k in ('acc','acc_norm') if k in score],
        primary_metric_policy='Project display choice; native GISP metrics are all retained',
        gisp_corrections=['Rendered SIQA answerA/B/C instead of literal placeholders'] if loader.name=='siqa' else [])
    score['evaluation_protocol']='stripv14_gisp_zero_shot_siqa_rendered_v1'
    score['source_harness']=str(HARNESS)
    from .mixed import MixedRowsLinear
    mixed=[m for m in model.modules() if isinstance(m,MixedRowsLinear)]
    if mixed:
        score['native_mixed_precision']=dict(linears=len(mixed),
            fused_w4a16=bool(torch.device(device).type=='cuda' and all(m.fused for m in mixed)),
            backend='accel.w4a16' if torch.device(device).type=='cuda' and all(m.fused for m in mixed) else 'reference dequantization',
            attention_and_mlp_dimensions_preserved=True)
    from .hybrid import HybridMLP
    hybrid=[m for m in model.modules() if isinstance(m,HybridMLP)]
    if hybrid:
        score['native_hybrid_precision']=dict(mlps=len(hybrid),attention='BF16 dense structural projections',
            mlp='Channel-coupled BF16 / packed INT4',backend='accel.v14_w4a16' if torch.device(device).type=='cuda' and all(m.fused for m in hybrid) else 'reference dequantization')
    return score,pred


def quality(candidate,teacher,accuracy_drop=.01,kl_limit=.02):
    details={}
    for name,(score,(logits,targets)) in candidate.items():
        original,(ref,ref_targets)=teacher[name]
        if not torch.equal(targets,ref_targets):raise ValueError('Verification example ordering changed')
        p=ref.softmax(-1);kl=float((p*(ref.log_softmax(-1)-logits.log_softmax(-1))).sum(-1).mean().clamp_min(0))
        details[name]=dict(accuracy=score['accuracy'],teacher_accuracy=original['accuracy'],teacher_choice_kl=kl)
    macro=sum(r['accuracy'] for r in details.values())/len(details)
    reference=sum(r['teacher_accuracy'] for r in details.values())/len(details)
    kl=sum(r['teacher_choice_kl'] for r in details.values())/len(details)
    return dict(accepted=macro>=reference-accuracy_drop and kl<=kl_limit,macro_accuracy=macro,
        teacher_macro_accuracy=reference,mean_choice_kl=kl,by_task=details)
