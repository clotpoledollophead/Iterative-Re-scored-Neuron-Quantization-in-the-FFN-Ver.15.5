"""Split training questions before any DEU fitting or candidate selection."""
import hashlib,json
from methods.stripv15.data import prepare as prepare_v15
from methods.stripv14.gisp_obqa import Guide

def positions(labels,example):
    valid=(labels[0]!=-100).nonzero().flatten()
    valid=valid[valid>0]-1
    if not len(valid):raise ValueError('No answer prediction positions')
    return valid[[(example*2654435761+104729)%len(valid)]]

def split(guide,selection_options=64):
    groups={}
    for i in range(len(guide.records)):
        meta=guide.sample_metadata(i);groups.setdefault(meta['option_group'],[]).append(i)
    if len(groups)<2:raise ValueError('Need disjoint fit and selection questions')
    fit=[];held=[]
    for j,ids in enumerate(groups.values()):
        if len(ids)!=guide.sample_metadata(ids[0])['option_count']:raise ValueError('Incomplete question')
        (held if j%4==3 else fit).extend(ids)
    if not held:
        held=list(groups.values())[-1];fit=[i for i in fit if i not in held]
    chosen=[]
    for ids in groups.values():
        if ids[0] not in set(held):continue
        if chosen and len(chosen)+len(ids)>selection_options:break
        chosen.extend(ids)
    ordered=fit+chosen
    sub=Guide([guide.records[i] for i in ordered],[guide.sample_metadata(i) for i in ordered])
    sub.fit_count=len(fit)
    sub.fit_groups=sorted({guide.sample_metadata(i)['option_group'] for i in fit})
    sub.selection_groups=sorted({guide.sample_metadata(i)['option_group'] for i in chosen})
    if set(sub.fit_groups)&set(sub.selection_groups):raise AssertionError('Fit/selection overlap')
    info=dict(fit_source_indices=sorted({guide.sample_metadata(i)['source_index'] for i in fit}),
        selection_source_indices=sorted({guide.sample_metadata(i)['source_index'] for i in held}),
        used_selection_source_indices=sorted({guide.sample_metadata(i)['source_index'] for i in chosen}),
        fit_options=len(fit),selection_options=len(chosen),
        position_rule='One deterministic uniformly indexed answer-prediction position per option; uniform option weight; complete-answer margin gradient',
        fit_fraction_rule='Three of each four training questions; final question fallback if fewer than four')
    info['split_sha256']=hashlib.sha256(json.dumps(info,sort_keys=True).encode()).hexdigest()
    return sub,info

def prepare(tokenizer,task,tokens=64000,seed=0,selection_options=64):
    guide,manifest=prepare_v15(tokenizer,[task],total_tokens=tokens,seed=seed)
    guide,info=split(guide,selection_options)
    manifest.update(split=info,dataset_conditioned=True)
    return guide,manifest
