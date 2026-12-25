"""GISP data by default; the original positive-only sampler is explicit legacy code."""
import hashlib,json
import torch
from torch.utils.data import DataLoader
from .evaluation import task_for,Loader


def prepare_balanced(tokenizer,tasks,*,seed=25252,guide_size=16,search_size=64,verify_size=32,max_length=256,batch=4):
    if min(guide_size,search_size,verify_size,max_length,batch)<1:raise ValueError('Data sizes and batch must be positive')
    rows=[];search={};verify={};manifest={}
    for name in tasks:
        task=task_for(name);raw=task.training_docs()
        needed=guide_size+search_size+verify_size
        if len(raw)<needed:raise ValueError(f'{name}: {needed} disjoint training examples required, only {len(raw)} available')
        indices=torch.randperm(len(raw),generator=torch.Generator().manual_seed(seed)).tolist()
        roles=dict(guide=indices[:guide_size],search=indices[guide_size:guide_size+search_size],verify=indices[guide_size+search_size:needed])
        manifest[name]=dict(training_examples=len(raw),indices=roles,task=task.config.task,
            dataset=task.config.dataset_path,config=task.config.dataset_name,guide_max_length=max_length)
        for index in roles['guide']:
            doc=raw[index];requests=task.construct_requests(doc,task.fewshot_context(doc,0),metadata=(name,index,1))
            target=task.doc_to_text(doc) if task.multiple_input else task.doc_to_target(doc)
            if isinstance(target,str):
                choices=task.doc_to_choice(doc);target=choices.index(target) if target in choices else int(target)
            text=''.join(requests[int(target)].args)
            ids=tokenizer(text,add_special_tokens=False)['input_ids'][-max_length:]
            if not ids:raise ValueError('Empty calibration sequence')
            rows.append(dict(input_ids=ids,attention_mask=[1]*len(ids)))
        search[name]=Loader(name,tokenizer,raw.select(roles['search']),batch)
        verify[name]=Loader(name,tokenizer,raw.select(roles['verify']),batch)
    # Interleave tasks: position caps must not consume only the first task's guide.
    rows=[rows[t*guide_size+i] for i in range(guide_size) for t in range(len(tasks))]
    def collate(items):return tokenizer.pad(items,return_tensors='pt')
    loader=DataLoader(rows,batch_size=1,collate_fn=collate)
    encoded=json.dumps(manifest,sort_keys=True).encode()
    return loader,search,verify,dict(tasks=manifest,seed=seed,sha256=hashlib.sha256(encoded).hexdigest(),
        split_policy='seeded original training indices; disjoint guide/search/verify; round-robin tasks')


# Public default: every supported task uses the audited all-option GISP adapter.
from .gisp_data import prepare
