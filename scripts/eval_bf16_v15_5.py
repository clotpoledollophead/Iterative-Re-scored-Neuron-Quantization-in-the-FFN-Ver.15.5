"""Evaluate the original BF16 Qwen3-4B on the 8 tasks with exactly the STRIP v15.5 evaluation path
(methods.stripv14.evaluation: same Loader, task configs, SIQA rendering, batch 4 with OOM fallback, same model loading).
Outputs: outputs/stripv15_5_1bit/Qwen3-4B/bf16_baseline/<task>/{metrics.json,predictions.jsonl} and summary.json.
Resumable: tasks that already have metrics.json are skipped."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT))
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from methods.stripv14.evaluation import Loader,TASKS,CACHE,evaluate

MODEL='Qwen/Qwen3-4B';OUT=ROOT/'outputs/stripv15_5_1bit/Qwen3-4B/bf16_baseline'
def log(**e):e['time']=time.strftime('%Y-%m-%d %H:%M:%S');print(json.dumps(e),flush=True)

tokenizer=AutoTokenizer.from_pretrained(MODEL,cache_dir=str(CACHE),local_files_only=True)
if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
model=AutoModelForCausalLM.from_pretrained(MODEL,cache_dir=str(CACHE),local_files_only=True,
    torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval().requires_grad_(False)
revision=getattr(model.config,'_commit_hash',None);log(event='loaded',model=MODEL,revision=revision)
summary=dict(model=MODEL,model_revision=revision,method='dense BF16, unmodified',datasets={})
for task in TASKS:
    dest=OUT/task;f=dest/'metrics.json'
    if f.exists():summary['datasets'][task]=json.loads(f.read_text());log(event='skip',task=task);continue
    log(event='evaluate_task',task=task);batch=4
    while True:
        loader=Loader(task,tokenizer,batch=batch);loader.collect_resources=True
        try:
            with torch.no_grad():score,_=evaluate(model,loader,'cuda')
            break
        except torch.cuda.OutOfMemoryError:
            if batch==1:raise
            batch=max(1,batch//2);torch.cuda.empty_cache()
    dest.mkdir(parents=True,exist_ok=True);score['model_revision']=revision
    f.write_text(json.dumps(score,indent=1)+'\n')
    with (dest/'predictions.jsonl').open('w') as g:
        for p in loader.last_predictions:g.write(json.dumps(p)+'\n')
    summary['datasets'][task]=score;log(event='done',task=task,acc=score.get('acc'),acc_norm=score.get('acc_norm'))
(OUT/'summary.json').write_text(json.dumps(summary,indent=1)+'\n')
log(event='complete',acc={t:round(s['acc'],4) for t,s in summary['datasets'].items()})
