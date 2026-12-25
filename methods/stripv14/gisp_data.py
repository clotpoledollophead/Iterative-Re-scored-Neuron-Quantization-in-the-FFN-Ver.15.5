"""All V14 task data: native GISP builders, explicit corrections and audited group metadata."""
import ast,hashlib,logging,random,re
from pathlib import Path
import numpy as np
import torch
from .evaluation import task_for,Loader,TASKS
from .gisp_obqa import SOURCE,Guide
NATIVE=dict(boolq='get_boolq',arce='get_arc_easy',arcc='get_arc_challenge',hellaswag='get_hellaswag',
            obqa='get_openbookqa',winogrande='get_winogrande',piqa='get_piqa')
ESTIMATE=dict(boolq='estimate_seqlen_boolq',arce='estimate_seqlen_arc_easy',arcc='estimate_seqlen_arc_challenge',
              hellaswag='estimate_seqlen_hellaswag',obqa='estimate_seqlen_openbookqa',winogrande='estimate_seqlen_winogrande',piqa='estimate_seqlen_piqa')


class TrackedDataset:
    def __init__(self,data,name,split,trace,correct=True):self.data=data;self.name=name;self.split=split;self.trace=trace;self.correct=correct
    def __len__(self):return len(self.data)
    def normalize(self,row):
        row=dict(row);index=row.pop('__v14_source_index')
        if self.name=='boolq' and 'answer' not in row:row['answer']=bool(row['label'])
        if self.name=='winogrande' and self.correct:row['answer']=int(row['answer'])
        return int(index),row
    def __getitem__(self,index):return self.normalize(self.data[int(index)])[1]
    def __iter__(self):
        for raw in self.data:
            index,row=self.normalize(raw)
            if self.split=='train':self.trace.append((index,row))
            yield row
    def shuffle(self,seed):return TrackedDataset(self.data.shuffle(seed),self.name,self.split,self.trace,self.correct)


def native_environment(name,correct=True):
    if name not in NATIVE:raise ValueError('No native GISP builder for '+name)
    tree=ast.parse(SOURCE.read_text());needed={'TokenizerWrapper','preprocess',NATIVE[name],ESTIMATE[name]}
    nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in needed]
    state=dict(visited=[],loads=[])
    task=task_for(name)
    def load(path,*args,**kwargs):
        expected=dict(boolq=('boolq',None),arcc=('allenai/ai2_arc','ARC-Challenge'),arce=('allenai/ai2_arc','ARC-Easy'),
            hellaswag=('hellaswag',None),obqa=('allenai/openbookqa','main'),piqa=('piqa',None),winogrande=('winogrande','winogrande_xl'))
        requested=(path,args[0] if args else None)
        if requested!=expected[name]:raise ValueError('GISP upstream dataset signature changed: '+str(requested))
        split=kwargs['split'];state['loads'].append(dict(requested=path,config=args[0] if args else None,split=split,
            resolved=task.config.dataset_path,resolved_config=task.config.dataset_name,dataset_fingerprint=task.dataset[split]._fingerprint))
        data=task.dataset[split]
        data=data.add_column('__v14_source_index',range(len(data)))
        return TrackedDataset(data,name,split,state['visited'],correct)
    env=dict(torch=torch,np=np,re=re,random=random,logger=logging.getLogger('gisp_data'),load_dataset=load)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(SOURCE),'exec'),env)
    original=env[ESTIMATE[name]]
    def estimate(*args,**kwargs):
        value=original(*args,**kwargs);state['sequence_length']=value;return value
    env[ESTIMATE[name]]=estimate
    return env,state


def source_options(name,doc,env):
    if name=='boolq':return ['Yes','No'],0 if doc['answer'] else 1
    if name in ('arcc','arce','obqa'):
        return [s.strip() for s in doc['choices']['text']],doc['choices']['label'].index(doc['answerKey'].lstrip())
    if name=='hellaswag':return [env['preprocess'](s) for s in doc['endings']],int(doc['label'])
    if name=='winogrande':return [doc['sentence'].split('_',1)[1].strip()]*2,int(doc['answer'])-1
    if name=='piqa':
        return [doc['sol1'].strip(),doc['sol2'].strip()] if doc['label']==0 else [doc['sol2'].strip(),doc['sol1'].strip()],0
    raise ValueError(name)


def native_records(name,tokenizer,max_tokens,seed=0,correct=True):
    env,state=native_environment(name,correct)
    records,validation,used=env[NATIVE[name]](max_tokens,seed,tokenizer)
    groups=[];cursor=0;mismatches=0
    for source_index,doc in state['visited']:
        options,gold=source_options(name,doc,env)
        if any(len(tokenizer(s,add_special_tokens=False).input_ids)>=state['sequence_length'] for s in options):continue
        if cursor==len(records):break
        group=records[cursor:cursor+len(options)]
        if len(group)!=len(options):raise ValueError('Native GISP produced a partial option group')
        flags=[bool(r[2]) for r in group];mismatches+=flags!=[i==gold for i in range(len(options))]
        groups.append(dict(source_index=source_index,option_count=len(options),gold_index=gold,records=group));cursor+=len(options)
    if cursor!=len(records):raise AssertionError('Cannot account for every native GISP record')
    if correct and mismatches:raise AssertionError(f'{name}: incorrect native positive labels')
    corrections=[]
    if name=='boolq':corrections.append('Standalone boolq cache alias uses super_glue/boolq; label is exposed as boolean answer')
    if name=='winogrande':corrections.append('String answer 1/2 is normalized to integer for the native builder comparison')
    return records,validation,groups,dict(builder=NATIVE[name],native_builder=True,source=str(SOURCE),
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),sequence_length=state['sequence_length'],
        used_tokens=used,max_tokens=max_tokens,seed=seed,cache_loads=state['loads'],corrections=corrections,label_mismatches=mismatches)


def siqa_records(tokenizer,max_tokens,seed=0):
    """Explicit task-derived extension: GISP has no native SIQA calibration builder."""
    task=task_for('siqa');data=task.dataset['train'].add_column('__v14_source_index',range(len(task.dataset['train']))).shuffle(seed)
    def options(doc):
        requests=task.construct_requests(doc,task.fewshot_context(doc,0),metadata=('social_iqa',0,1))
        return [r.args for r in requests]
    indices=list(range(len(data)));random.Random(seed).shuffle(indices)
    lengths=[]
    for i in indices[:2000]:
        for ctx,answer in options(data[i]):lengths.append(len(tokenizer(ctx,add_special_tokens=False).input_ids)+len(tokenizer(answer,add_special_tokens=False).input_ids))
    seqlen=int(np.percentile(lengths,99));records=[];groups=[];used=0
    for doc in data:
        sequences=[]
        for ctx,answer in options(doc):
            q=tokenizer(ctx,add_special_tokens=False).input_ids;a=tokenizer(answer,add_special_tokens=False).input_ids
            if not a or len(a)>=seqlen:sequences=[];break
            q=q[-(seqlen-len(a)):];ids=q+a;labels=[-100]*len(q)+a;needed=len(ids)
            sequences.append((ids+[tokenizer.pad_token_id]*(seqlen-needed),labels+[-100]*(seqlen-needed),needed))
        if not sequences:continue
        needed=sum(s[2] for s in sequences)
        if used+needed>max_tokens:break
        gold=int(task.doc_to_target(doc));group=[]
        for j,(ids,labels,_) in enumerate(sequences):group.append((torch.tensor([ids]),torch.tensor([labels]),j==gold))
        records.extend(group);groups.append(dict(source_index=int(doc['__v14_source_index']),option_count=3,gold_index=gold,records=group));used+=needed
    return records,None,groups,dict(builder='GISP social_iqa task-derived extension',native_builder=False,
        sequence_length=seqlen,used_tokens=used,max_tokens=max_tokens,seed=seed,
        corrections=['No native SIQA calibration builder exists; use corrected GISP task requests for all three options'],label_mismatches=0)


def build_records(name,tokenizer,max_tokens,seed=0):
    value=siqa_records(tokenizer,max_tokens,seed) if name=='siqa' else native_records(name,tokenizer,max_tokens,seed)
    records,validation,groups,manifest=value
    if not records:raise ValueError(f'{name}: token budget too small for one complete question')
    digest=hashlib.sha256()
    for ids,labels,positive in records:
        if ids.shape!=labels.shape or not (labels!=-100).any():raise ValueError(f'{name}: invalid answer-token supervision')
        digest.update(ids.numpy().tobytes());digest.update(labels.numpy().tobytes());digest.update(bytes([bool(positive)]))
    manifest.update(dataset=name,questions=len(groups),option_sequences=len(records),
        positive_sequences=sum(bool(r[2]) for r in records),negative_sequences=sum(not bool(r[2]) for r in records),
        option_counts=sorted(set(g['option_count'] for g in groups)),tensor_sha256=digest.hexdigest(),
        actual_length_min=min(r[0].shape[1] for r in records),actual_length_max=max(r[0].shape[1] for r in records))
    return records,validation,groups,manifest


def save_artifact(dest,name,records,groups,validation):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    lengths=np.asarray([r[0].numel() for r in records]);path=dest/(name+'_calibration.npz')
    arrays=dict(input_ids=np.concatenate([r[0].numpy().ravel() for r in records]),labels=np.concatenate([r[1].numpy().ravel() for r in records]),
        offsets=np.concatenate([[0],np.cumsum(lengths)]),is_positive=np.asarray([r[2] for r in records],dtype=bool),
        source_question_indices=np.asarray([g['source_index'] for g in groups],dtype=np.int32),option_counts=np.asarray([g['option_count'] for g in groups],dtype=np.int32))
    if validation is not None:arrays['validation_encoding']=validation.input_ids.numpy()
    np.savez_compressed(path,**arrays);return str(path)


def prepare(tokenizer,tasks,*,total_tokens=512000,max_tokens_per_task=None,seed=0,search_size=64,verify_size=32,batch=4,artifact_dir=None):
    if not tasks or len(set(tasks))!=len(tasks):raise ValueError('Need distinct task names')
    if min(search_size,verify_size,batch)<=0:raise ValueError('Holdout and batch sizes must be positive')
    if tokenizer.pad_token_id is None:raise ValueError('Set a tokenizer pad token before GISP preprocessing')
    budget=max_tokens_per_task if max_tokens_per_task is not None else total_tokens//len(tasks)
    if budget<=0:raise ValueError('GISP token budget must be positive')
    allgroups={};manifests={};search={};verify={}
    for name in tasks:
        records,validation,groups,m=build_records(name,tokenizer,budget,seed);allgroups[name]=groups
        selected={g['source_index'] for g in groups};raw=task_for(name).training_docs()
        if len(raw)!=len(task_for(name).dataset['train']):raise ValueError('Task processing changed source question cardinality')
        candidates=[i for i in np.random.default_rng(seed).permutation(len(raw)).tolist() if i not in selected]
        if len(candidates)<search_size+verify_size:raise ValueError(f'{name}: calibration exhausted disjoint training holdout; lower token budget')
        a=candidates[:search_size];b=candidates[search_size:search_size+verify_size]
        search[name]=Loader(name,tokenizer,raw.select(a),batch);verify[name]=Loader(name,tokenizer,raw.select(b),batch)
        for loader in (search[name],verify[name]):loader.role='calibration_holdout';loader.split='training subset'
        m.update(search_indices=a,verify_indices=b,all_options_consumed_by_capture=True)
        if artifact_dir is not None:m['tensor_artifact']=save_artifact(artifact_dir,name,records,groups,validation)
        manifests[name]=m
    # Interleave complete questions, never individual options from unrelated questions.
    combined=[];metadata=[];group_id=0
    for index in range(max(len(v) for v in allgroups.values())):
        for name in tasks:
            if index>=len(allgroups[name]):continue
            g=allgroups[name][index]
            for j,r in enumerate(g['records']):
                combined.append(r);metadata.append(dict(dataset=name,option_group=group_id,option_index=j,
                    option_count=g['option_count'],is_positive=bool(r[2])))
            group_id+=1
    return Guide(combined,metadata),search,verify,dict(protocol='GISP native all-option calibration; explicit SIQA extension',
        seed=seed,per_task_max_tokens=budget,feature_sampling='V14: one visible feature position per option; distinct from GISP pruning statistics',tasks=manifests,option_sequences=len(combined),
        native_tasks=[n for n in tasks if n in NATIVE],extended_tasks=[n for n in tasks if n not in NATIVE])
