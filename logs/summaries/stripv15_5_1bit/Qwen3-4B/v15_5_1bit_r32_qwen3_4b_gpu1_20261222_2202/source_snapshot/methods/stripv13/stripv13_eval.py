"""V13: exact task definitions, requests and likelihood scoring from local GISP."""
import os
import sys
import json
import time
import hashlib
from pathlib import Path
from types import SimpleNamespace
import torch

ROOT = Path(__file__).resolve().parents[2]
HARNESS = ROOT.parent / 'GISP/modules/eval/lm-evaluation-harness'
CACHE = ROOT.parent / 'cache'
if not HARNESS.is_dir():
    HARNESS = CACHE / 'gisp_eval_deps'
for path in (CACHE/'gisp_eval_deps', HARNESS):
    sys.path.insert(0, str(path))
os.environ.setdefault('HF_EVALUATE_CACHE', str(CACHE/'evaluate'))
os.environ.setdefault('HF_MODULES_CACHE', str(CACHE/'modules'))
TASKS = dict(arcc='arc_challenge', arce='arc_easy', boolq='boolq', hellaswag='hellaswag',
             obqa='openbookqa', piqa='piqa', siqa='social_iqa', winogrande='winogrande')
_TASK_CACHE = {}


def task_for(name):
    if name not in _TASK_CACHE:
        from lm_eval.tasks import TaskManager
        from lm_eval.api.task import ConfigurableTask
        from lm_eval import utils
        manager = TaskManager()
        config = utils.load_yaml_config(manager.task_index[TASKS[name]]['yaml_path'])
        config['dataset_kwargs'] = dict(cache_dir=str(CACHE/'gisp_datasets'))
        task = ConfigurableTask(config=config)
        task.set_config('num_fewshot', 0)
        _TASK_CACHE[name] = task
    return _TASK_CACHE[name]


class Loader:
    """Evaluation-only loader; calibration continues to use the original policy."""
    def __init__(self, name, tokenizer, batch_size=1, role='eval', size=None, seed=25252):
        self.name, self.tokenizer, self.batch_size = name, tokenizer, batch_size
        self.task = task_for(name)
        if role == 'eval':
            self.dataset = self.task.test_docs() if self.task.has_test_docs() else self.task.validation_docs()
        else:
            data = self.task.training_docs()
            self.dataset = data.shuffle(seed=seed).select(range(min(size,len(data))))
        self.role = role
        self.calls = 0


@torch.no_grad()
def evaluate(model, loader, device, reference=None):
    from lm_eval.models.huggingface import HFLM
    from accel.integration import accelerated
    from methods.stripv11.stripv11_layers import tensor_bytes
    task = loader.task
    base = getattr(model, 'backbone', model)
    if getattr(loader, 'before_evaluate', None) is not None:
        loader.before_evaluate(model)
    wrapped = HFLM(pretrained=base, tokenizer=loader.tokenizer, batch_size=loader.batch_size)
    requests, lengths, golds = [], [], []
    digest = hashlib.sha256()
    for i, doc in enumerate(loader.dataset):
        ctx = task.fewshot_context(doc, num_fewshot=0)
        req = task.construct_requests(doc, ctx, metadata=(TASKS[loader.name], i, 1))
        requests.extend(req)
        lengths.append(len(req))
        gold = task.doc_to_text(doc) if task.multiple_input else task.doc_to_target(doc)
        if isinstance(gold,str):
            choices=task.doc_to_choice(doc)
            gold=choices.index(gold) if gold in choices else int(gold)
        golds.append(int(gold))
        digest.update(json.dumps([r.args for r in req],ensure_ascii=False).encode())
    resources=getattr(loader,"collect_resources",True)
    model_bytes=tensor_bytes(base) if resources else None
    cuda = torch.device(device).type == 'cuda'
    with accelerated(base, enabled=getattr(loader,'accel',True), w4_backend=getattr(loader,'w4_backend','tile_dequant')) as report:
        active_bytes=tensor_bytes(base) if resources else None
        allocated_before=torch.cuda.memory_allocated(device) if cuda and resources else None
        if cuda and resources:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter() if resources else None
        results = wrapped.loglikelihood(requests, disable_tqdm=True)
        if cuda and resources: torch.cuda.synchronize(device)
        elapsed = time.perf_counter()-start if resources else None
        allocated = torch.cuda.max_memory_allocated(device) if cuda and resources else None
        reserved = torch.cuda.max_memory_reserved(device) if cuda and resources else None
    values = torch.full((len(golds),max(lengths)), -1e30, dtype=torch.float32)
    normalized = values.clone()
    metric_values = {}
    offset = 0
    for i,(doc,n) in enumerate(zip(loader.dataset,lengths)):
        response=results[offset:offset+n];offset+=n
        values[i,:n]=torch.tensor([r[0] for r in response])
        normalized[i,:n]=values[i,:n]/torch.tensor([len(c) for c in task.doc_to_choice(doc)])
        for key,value in task.process_results(doc,response).items():
            if key in ('acc','acc_norm'): metric_values.setdefault(key,[]).append(float(value))
    targets=torch.tensor(golds)
    primary='acc_norm' if loader.name=='hellaswag' else 'acc'
    logits=normalized if primary=='acc_norm' else values
    metrics={k:sum(v)/len(v) for k,v in metric_values.items()}
    assert len(results)==sum(lengths) and torch.isfinite(logits).all()
    score=dict(**metrics,accuracy=metrics[primary],primary_metric=primary,samples=len(targets),
        margin=float((logits.gather(1,targets[:,None]).squeeze(1)-logits.scatter(1,targets[:,None],-torch.inf).logsumexp(1)).mean()),
        evaluation_seconds=elapsed,evaluation_ms_per_example=1000*elapsed/len(targets) if resources else None,
        evaluation_examples_per_second=len(targets)/elapsed if resources else None,evaluation_batch_size=loader.batch_size,
        registered_model_tensor_bytes=model_bytes,accelerated_model_tensor_bytes=active_bytes,
        cuda_allocated_before_evaluation_bytes=allocated_before,
        evaluation_extra_peak_cuda_bytes=allocated-allocated_before if cuda and resources else None,
        peak_cuda_allocated_bytes=allocated,peak_cuda_reserved_bytes=reserved,
        evaluation_protocol='GISP local lm-eval 0.4.2; zero-shot; no chat template',
        request_sha256=digest.hexdigest(),harness_path=str(HARNESS),acceleration=report,
        resource_measurement_enabled=resources,
        timing_scope='HFLM loglikelihood including first-use kernel compilation; concurrent GPU workloads' if resources else 'disabled')
    loader.calls += 1
    loader.last_score=score
    loader.last_predictions=[dict(id=i,prediction=int(logits[i].argmax()),reference=int(targets[i]),
        loglikelihood=values[i,:n].tolist(),normalized_loglikelihood=normalized[i,:n].tolist()) for i,n in enumerate(lengths)]
    return score,(logits,targets)


if __name__=='__main__':
    manifest={}
    for name in TASKS:
        t=task_for(name)
        docs=t.test_docs() if t.has_test_docs() else t.validation_docs()
        manifest[name]=dict(task=TASKS[name],dataset=t.config.dataset_path,config=t.config.dataset_name,
            samples=len(docs),train_samples=len(t.training_docs()),split='test' if t.has_test_docs() else 'validation',
            example_requests=[r.args for r in t.construct_requests(docs[0],t.fewshot_context(docs[0],0),metadata=(name,0,1))])
        print(name,manifest[name]['samples'],flush=True)
    dest=ROOT/'logs/launches/stripv13/dataset_manifest.json'
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
