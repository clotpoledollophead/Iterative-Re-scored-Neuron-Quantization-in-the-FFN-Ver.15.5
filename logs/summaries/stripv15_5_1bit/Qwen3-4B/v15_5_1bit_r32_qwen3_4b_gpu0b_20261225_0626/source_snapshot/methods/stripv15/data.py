"""Complete-choice training calibration using the same task requests as evaluation."""
import hashlib
import json

import numpy as np
import torch

from methods.stripv14.evaluation import task_for, gold_index, validate_document
from methods.stripv14.gisp_obqa import Guide


def encode_pair(tokenizer, context, continuation, max_length):
    """Mirror lm-eval's causal-LM context/continuation token boundary."""
    spaces=len(context)-len(context.rstrip())
    if spaces:
        continuation=context[-spaces:]+continuation
        context=context[:-spaces]
    if context:
        context_ids=tokenizer.encode(context,add_special_tokens=False)
        whole=tokenizer.encode(context+continuation,add_special_tokens=False)
        answer=whole[len(context_ids):]
    else:
        context_ids=[tokenizer.eos_token_id]
        answer=tokenizer.encode(continuation,add_special_tokens=False)
    if not answer or len(answer)>=max_length:
        return None
    context_ids=context_ids[-(max_length-len(answer)):]
    ids=context_ids+answer
    labels=[-100]*len(context_ids)+answer
    return torch.tensor([ids],dtype=torch.long),torch.tensor([labels],dtype=torch.long)


def prepare(tokenizer,tasks,*,total_tokens=512000,seed=0,max_length=512):
    if not tasks or total_tokens<1 or max_length<8:
        raise ValueError('Invalid V15 calibration configuration')
    budget=total_tokens//len(tasks)
    all_groups={};manifest={}
    for name in tasks:
        task=task_for(name)
        raw=task.training_docs()
        permutation=np.random.default_rng(seed).permutation(len(raw))
        selected=[];used=0;digest=hashlib.sha256()
        for index in permutation:
            doc=raw[int(index)]
            gold=validate_document(name,task,doc)
            requests=task.construct_requests(doc,task.fewshot_context(doc,0),metadata=(name,int(index),1))
            group=[]
            for choice,request in enumerate(requests):
                context,continuation=request.args
                encoded=encode_pair(tokenizer,context,continuation,max_length)
                if encoded is None:
                    group=[];break
                ids,labels=encoded
                group.append((ids,labels,choice==gold))
            if not group or len(group)!=len(task.doc_to_choice(doc)):
                continue
            needed=sum(ids.numel() for ids,_,_ in group)
            if selected and used+needed>budget:
                break
            if needed>budget:
                continue
            selected.append((int(index),group));used+=needed
            digest.update(json.dumps([r.args for r in requests],ensure_ascii=False).encode())
        if not selected:
            raise ValueError(f'{name}: no complete calibration questions fit token budget')
        all_groups[name]=selected
        manifest[name]=dict(dataset=name,training_split='train',questions=len(selected),
                            option_sequences=sum(len(g) for _,g in selected),tokens=used,
                            max_tokens=budget,seed=seed,max_length=max_length,
                            question_indices_sha256=hashlib.sha256(np.asarray([i for i,_ in selected],dtype=np.int32).tobytes()).hexdigest(),
                            request_sha256=digest.hexdigest(),
                            task_yaml=task.config.task)
    records=[];metadata=[];group_id=0
    for index in range(max(len(v) for v in all_groups.values())):
        for name in tasks:
            if index>=len(all_groups[name]):continue
            source_index,group=all_groups[name][index]
            for choice,row in enumerate(group):
                records.append(row)
                metadata.append(dict(dataset=name,option_group=group_id,
                                     option_index=choice,option_count=len(group),
                                     source_index=source_index,is_positive=bool(row[2])))
            group_id+=1
    return Guide(records,metadata),dict(protocol='task-derived complete-choice training calibration',
                                        total_token_budget=total_tokens,actual_tokens=sum(v['tokens'] for v in manifest.values()),
                                        seed=seed,tasks=manifest,option_sequences=len(records))
