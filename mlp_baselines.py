"""Frozen MLP baselines: native GISP scoring by default; explicit legacy answer-letter mode."""
import argparse
import json
import traceback
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from methods.stripv6.stripv6_layer_prompt import FrozenAnswerModel, answer_tokens
from data_processing.reasoning_prompt_data import choice_labels
from core.strip_common import evaluate
from methods.stripv11.stripv11_layers import PackedW4Linear, tensor_bytes
from core.lowbit import PackedLowBitLinear

BITS = {'baseline1bit': 1, 'baseline2bit': 2, 'baseline4bit': 4,
        'baseline8bit': 8, 'baselinebf16': 16}
LENGTH = dict(arcc=200, arce=200, boolq=900, hellaswag=360, obqa=128,
              piqa=240, siqa=128, winogrande=240)


class W8Linear(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        groups = F.pad(weight.detach().float(), (0, -self.in_features % 64)).reshape(self.out_features, -1, 64)
        scale = groups.abs().amax(-1) / 127
        scale.masked_fill_(scale == 0, 1)
        self.register_buffer('scales', scale)
        self.register_buffer('codes', (groups / scale.unsqueeze(-1)).round().clamp(-127,127).to(torch.int8))

    def forward(self, x):
        weight = (self.codes * self.scales.unsqueeze(-1)).flatten(1)[:, :self.in_features]
        return F.linear(x, weight.to(x.dtype))


def convert(base, mode):
    bits = BITS[mode]
    for layer in base.model.layers:
        for name in ('gate_proj', 'up_proj', 'down_proj'):
            linear = getattr(layer.mlp, name)
            if linear.bias is not None or linear.weight.dtype != torch.bfloat16:
                raise ValueError('Expected bias-free BF16 Qwen3 MLP')
            if bits != 16:
                converted = (PackedLowBitLinear(linear.weight, bits) if bits in (1, 2)
                             else PackedW4Linear(linear.weight) if bits == 4
                             else W8Linear(linear.weight))
                setattr(layer.mlp, name, converted)
    return base.eval()


@torch.no_grad()
def evaluate_gisp_task(base,tokenizer,args,task,output):
    from methods.stripv14.evaluation import Loader, evaluate as gisp_evaluate
    dest=output/task/args.run
    if (dest/'metrics.json').exists():raise FileExistsError('Use a fresh baseline run: '+str(dest))
    loader=Loader(task,tokenizer,batch=args.batch);score,_=gisp_evaluate(base,loader,'cuda')
    result=dict(run=args.run,mode=args.mode,model=args.model,task=task,optimization_steps=0,
        mlp_weight_bits=BITS[args.mode],model_tensor_bytes=tensor_bytes(base),attention_modified=False,
        execution_backend=('accel.lowbit fused packed dequantization/GEMM' if BITS[args.mode] in (1, 2)
                           else 'Reference PyTorch dequantization/GEMM'),
        quantization_scheme=('groupwise symmetric binary' if BITS[args.mode] == 1
                             else 'groupwise symmetric four-level' if BITS[args.mode] == 2
                             else None),group_size=64 if BITS[args.mode] in (1, 2) else None,
        **score)
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'predictions.jsonl').open('w') as f:
        for row in loader.last_predictions:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    formatted=json.dumps(result,indent=2,ensure_ascii=False)+'\n'
    (dest/'metrics.json').write_text(formatted)
    with args.task_log.open('a') as f:f.write(formatted)
    print(formatted,flush=True)


def evaluate_task(base, tokenizer, args, task, output):
    if args.evaluation_protocol=='gisp':return evaluate_gisp_task(base,tokenizer,args,task,output)
    path = Path('cache/stripv6_reasoning_matched_raw') / f'{task}-eval.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    choices = [['no','yes'] if task == 'boolq' else choice_labels(r['prompt']) for r in rows]
    symbols = sorted(set().union(*choices))
    model = FrozenAnswerModel(base, answer_tokens(tokenizer, symbols)).eval()
    for row, options in zip(rows, choices):
        label = row['response'].strip()
        if label not in options:
            raise ValueError(f'Invalid answer in {task}')
        row['label'] = symbols.index(label)
        row['mask'] = [s in options for s in symbols]

    def collate(batch):
        data = tokenizer([r['prompt'] for r in batch], truncation=True, padding=True,
                         max_length=LENGTH[task], return_tensors='pt')
        data['labels'] = torch.tensor([r['label'] for r in batch])
        data['choice_mask'] = torch.tensor([r['mask'] for r in batch])
        return data

    loader = DataLoader(rows, batch_size=args.batch, collate_fn=collate)
    score, (logits, targets) = evaluate(model, loader, base.device)
    if len(targets) != len(rows) or not torch.isfinite(logits).all():
        raise RuntimeError('Incomplete evaluation or nonfinite scores')
    result = dict(run=args.run, mode=args.mode, model=args.model, task=task, optimization_steps=0,
                  mlp_weight_bits=BITS[args.mode], model_tensor_bytes=tensor_bytes(base),
                  layers=len(base.model.layers), group_size=None if BITS[args.mode]==16 else 64,
                  input_file=str(path), max_length=LENGTH[task], batch_size=args.batch, **score)
    dest = output / task
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/'predictions.jsonl').open('w') as f:
        for i, pred in enumerate(logits.argmax(-1).tolist()):
            print(json.dumps(dict(id=rows[i].get('id',i), prediction=symbols[pred],
                                  reference=symbols[targets[i].item()])), file=f)
    formatted = json.dumps(result, indent=2, ensure_ascii=False)
    (dest/'metrics.json').write_text(formatted+'\n')
    with args.task_log.open('a') as log:
        print(formatted, file=log)
    print(formatted, flush=True)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=BITS, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--evaluation-protocol',choices=['gisp','legacy_answer_letter'],default='gisp')
    p.add_argument('--tasks', nargs='+', choices=LENGTH, default=list(LENGTH))
    args = p.parse_args()
    output = Path('outputs/baselines') / args.mode / args.model.split('/')[-1]
    opts = dict(cache_dir='/workspace/P78123011/cache', local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, **opts)
    tokenizer.padding_side='left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token=tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, **opts)
    base.requires_grad_(False).cuda()
    convert(base, args.mode)
    failed = []
    for task in args.tasks:
        log_dir = Path('logs/baselines') / args.mode / args.model.split('/')[-1] / task
        if args.evaluation_protocol=='gisp':log_dir=log_dir/args.run
        log_dir.mkdir(parents=True, exist_ok=True)
        args.task_log = log_dir / f'logging_{args.mode}.log'
        with args.task_log.open('a') as log:
            print('START', args.run, args.mode, args.model, task, file=log)
        print('START', args.mode, args.model, task, flush=True)
        while True:
            try:
                evaluate_task(base, tokenizer, args, task, output)
                break
            except torch.cuda.OutOfMemoryError:
                if args.batch == 1:
                    raise
                args.batch //= 2
            except Exception:
                with args.task_log.open('a') as log:
                    traceback.print_exc(file=log)
                traceback.print_exc()
                failed.append(task)
                break
            torch.cuda.empty_cache()
    if failed:
        raise RuntimeError(f'Failed tasks {failed}')


if __name__ == '__main__':
    main()
