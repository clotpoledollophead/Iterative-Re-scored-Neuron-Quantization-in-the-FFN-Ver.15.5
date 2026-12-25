"""Execute GISP's unmodified OBQA builder with the existing local dataset cache."""
import ast,hashlib,json,logging,random
from pathlib import Path
import numpy as np
import torch
from datasets import load_dataset
from .evaluation import CACHE,task_for,Loader
SOURCE=Path(__file__).resolve().parents[3]/'GISP/modules/data/data_prune_ds.py'


def builder():
    # Execute the actual source definitions, not a rewritten tokenizer pipeline.
    # Restrict extraction to this self-contained builder and its two dependencies
    # so unrelated GISP framework imports cannot change the experiment environment.
    tree=ast.parse(SOURCE.read_text());names={'TokenizerWrapper','estimate_seqlen_openbookqa','get_openbookqa'}
    selected=[node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names]
    if len(selected)!=3:raise RuntimeError('GISP OBQA source definitions changed')
    def cached_dataset(path,*args,**kwargs):
        # The cached historical HF task uses the legacy alias for the same corpus.
        # Verify against the task dataset below; only its cache lookup name differs.
        if path=='allenai/openbookqa':path='openbookqa'
        kwargs['cache_dir']=str(CACHE/'gisp_datasets')
        return load_dataset(path,*args,**kwargs)
    env=dict(torch=torch,np=np,random=random,logger=logging.getLogger('gisp_obqa'),load_dataset=cached_dataset)
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(SOURCE),'exec'),env)
    return env


class Guide:
    gisp_all_options=True
    def __init__(self,records,metadata=None):
        self.records=records;self.option_metadata=metadata;self.reset_cache()
    def sample_metadata(self,index):
        if self.option_metadata is not None:return dict(self.option_metadata[index])
        return dict(dataset='obqa',option_group=index//4,option_index=index%4,option_count=4,is_positive=bool(self.records[index][2]))
    def probe_indices(self,limit):
        if limit<=0:return set()
        groups={}
        for i in range(len(self.records)):
            meta=self.sample_metadata(i);groups.setdefault(meta['option_group'],[]).append(i)
        selected=[]
        for indices in groups.values():
            if len(indices)!=self.sample_metadata(indices[0])['option_count']:raise ValueError('Incomplete calibration option group')
            if selected and len(selected)+len(indices)>limit:break
            selected.extend(indices)
        return set(selected)
    def reset_cache(self):self.prefix_inputs=[];self.cache_layer=None
    def cache_first(self,module,args,kwargs):
        from .calibration import move
        self.prefix_inputs.append((move(args,'cpu'),move({k:v for k,v in kwargs.items() if k!='past_key_values'},'cpu')))
    def run_cached(self,model,index,example):
        from .calibration import move
        device=next(model.parameters()).device;a,k=self.prefix_inputs[example]
        return model.model.layers[index](*move(a,device),**move(k,device))
    @torch.no_grad()
    def advance(self,model,index):
        from .calibration import move
        if self.cache_layer!=index:raise ValueError('GISP progressive prefix cache out of order')
        for example,(a,k) in enumerate(self.prefix_inputs):
            if example%512==0 and getattr(self,'progress',None):self.progress(dict(event='gisp_prefix_advance_progress',layer=index,options_done=example,options_total=len(self.records)))
            value=self.run_cached(model,index,example)
            value=value[0] if isinstance(value,tuple) else value
            value=move(value,'cpu')
            if a:a=(value,*a[1:])
            else:k=dict(k,hidden_states=value)
            self.prefix_inputs[example]=(a,k)
        self.cache_layer=index+1
    def __len__(self):return len(self.records)
    def __iter__(self):
        for example,(ids,labels,positive) in enumerate(self.records):
            if example%512==0 and getattr(self,'progress',None):self.progress(dict(event='gisp_capture_progress',cache_layer=self.cache_layer,options_done=example,options_total=len(self.records)))
            # Preserve all original padded token IDs. Derive the visible extent
            # from GISP's supervised answer span without retokenizing anything.
            visible=(labels[0]!=-100).nonzero().flatten()
            if not len(visible):raise ValueError('GISP emitted no answer tokens')
            mask=torch.arange(ids.shape[1])[None,:]<=int(visible[-1])
            yield dict(input_ids=ids,attention_mask=mask.long())


def prepare(tokenizer,*,max_tokens=512000//7,seed=0,search_size=64,verify_size=32,batch=4,artifact_dir=None):
    # Compatibility entry point; every dataset now shares one audited adapter.
    from .gisp_data import prepare as prepare_all
    guide,search,verify,manifest=prepare_all(tokenizer,['obqa'],max_tokens_per_task=max_tokens,seed=seed,
        search_size=search_size,verify_size=verify_size,batch=batch,artifact_dir=artifact_dir)
    result=dict(manifest['tasks']['obqa'],protocol=manifest['protocol'],
        reference_budget='GISP cmqa_no_pad: total_budget=512000 / 7 tasks',all_options_consumed_by_capture=True)
    return guide,search,verify,result
