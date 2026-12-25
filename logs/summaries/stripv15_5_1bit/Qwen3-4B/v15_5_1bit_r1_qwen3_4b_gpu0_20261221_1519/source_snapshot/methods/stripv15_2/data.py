"""Identical question split to V15.1; common eight-position samples across layers."""
import hashlib,json
import torch
from methods.stripv15_1.data import prepare as original_prepare

def positions(labels,example,seed=0,samples=8):
    answer=(labels[0]!=-100).nonzero().flatten()
    answer=answer[answer>0]
    if not len(answer):raise ValueError('No answer tokens')
    total=int(answer.max())
    generator=torch.Generator().manual_seed((seed+example*2654435761+104729)%(2**63-1))
    chosen=torch.randperm(total,generator=generator)[:min(samples,total)].sort().values
    return chosen,total

def prepare(tokenizer,task,tokens=64000,seed=0,selection_options=64):
    guide,manifest=original_prepare(tokenizer,task,tokens,seed,selection_options)
    guide.position_samples=[positions(labels,j,seed) for j,(_,labels,_) in enumerate(guide.records)]
    samples=[dict(option=j,positions=p.tolist(),eligible_count=t,expansion=t/len(p)) for j,(p,t) in enumerate(guide.position_samples)]
    manifest['position_sampling']=dict(rule='Eight uniform positions without replacement before the last answer token; shared across layers',seed=seed,samples=samples)
    manifest['position_sampling']['sha256']=hashlib.sha256(json.dumps(samples,sort_keys=True).encode()).hexdigest()
    manifest['split']['position_rule']='Eight common uniform causal positions per option, including context; question-balanced aggregation'
    return guide,manifest
