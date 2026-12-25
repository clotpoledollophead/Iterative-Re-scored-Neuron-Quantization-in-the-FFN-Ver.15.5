"""Frozen pretrained LM answer scoring for layer-order v6 pruning. No training."""
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

import core.fisher_runtime as fisher_runtime
import methods.stripv6.stripv6_layer_runtime as runtime
from methods.stripv4.stripv4_runtime import TARGETS
from methods.stripv6.stripv6_prompt_runtime import ProjectionSlot
from data_processing.reasoning_prompt_data import choice_labels, label_spec, encode_labels


class FrozenAnswerModel(nn.Module):
    def __init__(self, model, token_groups):
        super().__init__()
        self.backbone = model.requires_grad_(False)
        self.config = model.config
        self.token_groups = token_groups

    def forward(self, input_ids, attention_mask, labels=None, choice_mask=None, **kwargs):
        # Use the unchanged pretrained transformer and LM head. Only answer-token
        # rows of the head are materialized; no random classifier is introduced.
        outputs = self.backbone.model(input_ids=input_ids, attention_mask=attention_mask,
                                      use_cache=False, return_dict=True)
        last = (torch.arange(attention_mask.shape[1], device=input_ids.device)[None, :] * attention_mask).max(-1).values
        hidden = outputs.last_hidden_state[torch.arange(len(input_ids), device=input_ids.device), last]
        head = self.backbone.get_output_embeddings()
        scores=[]
        for group in self.token_groups:
            ids=torch.tensor(group,device=hidden.device)
            bias=None if head.bias is None else head.bias.index_select(0,ids)
            values=F.linear(hidden,head.weight.index_select(0,ids),bias).float()
            scores.append(values.logsumexp(-1))
        logits=torch.stack(scores,-1)
        if choice_mask is not None:
            logits=logits.masked_fill(~choice_mask.bool(),torch.finfo(logits.dtype).min)
        loss=F.cross_entropy(logits,labels) if labels is not None else None
        return SimpleNamespace(logits=logits,loss=loss)


def answer_tokens(tokenizer, symbols):
    groups=[]
    for symbol in symbols:
        ids=[]
        for text in (symbol, ' '+symbol):
            encoded=tokenizer.encode(text,add_special_tokens=False)
            if len(encoded)==1 and encoded[0] not in ids:ids.append(encoded[0])
            elif len(encoded)>1:
                # SentencePiece may insert a standalone whitespace prefix when
                # encoding an isolated label. Keep only an exact label token.
                prefix=tokenizer.decode(encoded[:-1],skip_special_tokens=False)
                last=tokenizer.decode(encoded[-1:],skip_special_tokens=False)
                if not prefix.strip() and last.strip()==symbol and encoded[-1] not in ids:
                    ids.append(encoded[-1])
        if not ids:raise ValueError(f'No single-token answer representation for {symbol!r}')
        groups.append(ids)
    return groups


def run(args, *, pruning_runtime=runtime, wrap_projections=True):
    runtime=pruning_runtime
    from run_reasoning import task_to_info
    if args.reasoning_input_format != 'prompt_response' or not args.train_file or not args.validation_file:
        raise ValueError('Pure prompt mode requires the existing local prompt_response train/evaluation files')
    if args.adapter_path:
        raise ValueError('Pure prompt mode uses no adapter checkpoint')
    args.num_train_epochs=args.max_train_steps=0
    args.action='evaluate'
    logger=runtime.make_logger(args)
    runtime.log_record(logger,'hyperparameters',**vars(args), adaptation='pure_prompt',
                       optimization_steps=0,lora_parameters=0,learned_prompt_parameters=0)
    raw=fisher_runtime.local_data(args,task_to_info[args.task_name][2],task_to_info[args.task_name][3])
    _,mapping=label_spec(raw,args.task_name)
    if args.task_name=='boolq':symbols=['no','yes']
    else:symbols=sorted({symbol for split in raw.values() for row in split for symbol in choice_labels(row['prompt'])})
    tokenizer=AutoTokenizer.from_pretrained(args.model_name_or_path,cache_dir=args.cache_dir)
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    tokenizer.padding_side='left'
    groups=answer_tokens(tokenizer,symbols)

    def encode(batch):
        values=tokenizer(batch['prompt'],max_length=args.max_length,truncation=True,padding=False)
        # Indices match the original per-question option ordering for ARC and
        # existing global response mapping for the remaining native tasks.
        original=encode_labels(batch,args.task_name,mapping)
        masks=[];labels=[]
        for prompt,response,index in zip(batch['prompt'],batch['response'],original):
            available=['no','yes'] if args.task_name=='boolq' else choice_labels(prompt)
            masks.append([symbol in available for symbol in symbols])
            labels.append(symbols.index(str(response).strip()))
        values.update(labels=labels,choice_mask=masks,split_label=original)
        return values
    data=raw.map(encode,batched=True,remove_columns=raw['train'].column_names)
    training=data[task_to_info[args.task_name][2]].class_encode_column('split_label')
    official=data[task_to_info[args.task_name][3]]
    def collate(items):
        batch=tokenizer.pad([dict(input_ids=row['input_ids'],attention_mask=row['attention_mask']) for row in items],return_tensors='pt')
        batch['labels']=torch.tensor([row['labels'] for row in items])
        batch['choice_mask']=torch.tensor([row['choice_mask'] for row in items],dtype=torch.bool)
        return batch
    def loader(dataset):return DataLoader(dataset,batch_size=args.per_device_eval_batch_size,collate_fn=collate)
    base=AutoModelForCausalLM.from_pretrained(args.model_name_or_path,cache_dir=args.cache_dir,
                                            torch_dtype=getattr(torch,args.torch_dtype))
    if wrap_projections:
        for name,module in list(base.named_modules()):
            if name.rsplit('.',1)[-1] in TARGETS:
                parent,_,child=name.rpartition('.')
                setattr(base.get_submodule(parent),child,ProjectionSlot(module))
    model=FrozenAnswerModel(base,groups).to('cuda:0' if torch.cuda.is_available() else 'cpu').eval()
    if any(p.requires_grad for p in model.parameters()):raise ValueError('Pure prompt evaluation must have zero trainable parameters')
    if args.mode.startswith('stripv12_'):
        indices = torch.randperm(len(training),generator=torch.Generator().manual_seed(args.seed))
        selected = indices[:args.stripv12_samples].tolist()
        guide = training.select(selected)
        config = dict(vars(args), calibration_indices=selected, answer_symbols=symbols)
        (Path(args.output_dir)/'run_config.json').write_text(json.dumps(config,indent=2)+'\n')
        return runtime.run(model,loader(guide),loader(official),args,logger,
                           tokenizer=tokenizer,symbols=symbols)
    guide_size,search_size,verify_size=args.stripv6_guide_samples,args.stripv6_search_samples,args.stripv6_verify_samples
    def split(dataset,size,seed,role):
        counts=Counter(dataset['split_label'])
        options={}
        if min(counts.values())>=2 and min(size,len(dataset)-size)>=len(counts):options['stratify_by_column']='split_label'
        else:runtime.log_record(logger,'hyperparameters',split=role,split_strategy='seeded_random',label_counts=dict(counts))
        return dataset.train_test_split(test_size=size,seed=seed,**options)
    partition=split(training,guide_size+search_size+verify_size,args.seed,'fit_holdout')
    fit,held=partition['train'],partition['test']
    partition=split(held,verify_size,args.seed+1,'verification')
    verify=partition['test'].remove_columns('split_label')
    partition=split(partition['train'],guide_size,args.seed+2,'guide')
    guide=partition['test'].remove_columns('split_label')
    search=partition['train'].remove_columns('split_label')

    runtime.log_record(logger,'hyperparameters',fit_samples=len(fit),fit_unused=True,
        actual_guide_samples=len(guide),actual_search_samples=len(search),actual_verify_samples=len(verify),
        evaluation_samples=len(official),answer_symbols=symbols,answer_token_ids=groups,
        answer_scoring='logsumexp of unspaced/spaced single-token label aliases at final visible input position')
    root=Path(args.output_dir)
    (root/'run_config.json').write_text(json.dumps(vars(args),indent=2)+'\n')
    (root/'answer_scoring.json').write_text(json.dumps(dict(symbols=symbols,token_ids=groups,
        trainable_parameters=0,optimization_steps=0,input_format='original prompt_response',
        scoring='sum of conditional next-token probabilities for single-token answer aliases; invalid choices masked'),indent=2)+'\n')
    extra=dict(tokenizer=tokenizer) if args.mode=='stripv11' else {}
    return runtime.run(model,loader(guide),loader(official),args,logger,search_loader=loader(search),verify_loader=loader(verify),**extra)
