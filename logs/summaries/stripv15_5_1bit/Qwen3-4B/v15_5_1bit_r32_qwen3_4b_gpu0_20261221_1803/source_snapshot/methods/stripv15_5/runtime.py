"""V15.1-style average layer counts with fresh importance every round."""
import copy,hashlib,json,math,time
from dataclasses import dataclass,asdict
from pathlib import Path
import numpy as np
import torch
from methods.stripv15.runtime import savings_table
from methods.stripv15_1.runtime import MixedMLP151
from methods.stripv15_2.runtime import restore_checkpoint,nonpersistent_buffers,choice_kl,fit_inputs,output_error
from methods.stripv14.runtime import sections
from .scoring import rescore

def algorithm(bits):return f'mlp_currentstate_iterative_deu_int{bits}_uniform_layers_v1'
ALGORITHM=algorithm(1)
@dataclass
class Settings:
    savings:float
    bits:int=1
    group_size:int=64
    rounds:int=32
    tolerance:float=.005
    mlp_max_output_error:float=.05
    def validate(self):
        if not 0<self.savings<1 or self.bits not in (1,2) or self.group_size!=64 or self.rounds<1:raise ValueError('Invalid V15.5 settings')
        if not 0<self.tolerance<1:raise ValueError('Invalid storage tolerance')

def membership_hash(memberships):
    return hashlib.sha256(json.dumps([sorted(ids) for ids in memberships],separators=(',',':')).encode()).hexdigest()

def select_increment(scores,memberships,tables,before,saving,tolerance=.005):
    """One common count for equal-width layers; scores only select identities."""
    if not tables or not all(np.array_equal(table,tables[0]) for table in tables):raise ValueError('Equal MLP storage geometry required')
    current_counts=[len(ids) for ids in memberships]
    if len(set(current_counts))!=1:raise ValueError('Current layer counts are not uniform')
    fixed=before-sum(int(t[0]) for t in tables)
    curve=fixed+np.stack(tables).sum(0)
    reserve=min(1048576,math.floor(.001*before));ceiling=math.floor((1-saving)*before)-reserve
    eligible_counts=np.arange(len(curve))>=current_counts[0]
    feasible=np.flatnonzero(eligible_counts&(curve<=ceiling)&(curve>=math.ceil((1-saving-tolerance)*before)))
    if not len(feasible):raise ValueError('No feasible uniform layer count for scheduled saving')
    count=int(feasible[0]);result=[];rankings={}
    for i,(row,ids) in enumerate(zip(scores,memberships)):
        eligible=np.array([j for j in range(len(row['score'])) if j not in ids],dtype=np.int32)
        values=row['score'][eligible].numpy()
        order=eligible[np.lexsort((eligible,values))]
        selected=set(ids)|set(map(int,order[:count-len(ids)]))
        if len(selected)!=count:raise AssertionError('Uniform neuron count not achieved')
        result.append(selected);rankings[f'layer_{i}_remaining_order']=order
    return result,dict(added_count=(count-current_counts[0])*len(tables),uniform_count=count,bytes=int(curve[count]),saving=1-int(curve[count])/before,ceiling_bytes=ceiling),dict(uniform_storage_scan=curve,**rankings)

@torch.no_grad()
def compress(model,guide,factors,teacher,settings,emit=lambda **kw:None,save_scores=None,save_round=None,save_layer=None,resume_checkpoint=None,expected_fingerprints=None):
    settings.validate();start=time.perf_counter();before=sections(model);b0=before['total_bytes'];device=next(model.parameters()).device
    originals=[copy.deepcopy(layer.mlp).cpu() for layer in model.model.layers]
    tables=[]
    for source in originals:
        original=sum(t.numel()*t.element_size() for t in source.state_dict().values())
        tables.append(np.asarray([original-saved+4*k for k,saved in enumerate(savings_table(source,64,bits=settings.bits))],dtype=np.int64))
    memberships=[set() for _ in originals];history=[];initial_kl=choice_kl(model,guide,teacher);completed=0
    if resume_checkpoint is not None and Path(resume_checkpoint).exists():
        saved=torch.load(resume_checkpoint,map_location='cpu',weights_only=True);state=saved['v155_state']
        if state['settings']!=asdict(settings) or state['before']!=before:raise ValueError('Round-resume settings/model mismatch')
        if expected_fingerprints is not None and saved['source_fingerprints']!=expected_fingerprints:raise ValueError('Round-resume source fingerprints changed')
        completed=state['completed_round'];history=state['history'];initial_kl=state['initial_kl']
        if not 0<=completed<=settings.rounds:raise ValueError('Invalid completed round')
        restored=restore_checkpoint(resume_checkpoint,device)
        for i,layer in enumerate(restored.model.layers):
            memberships[i]=set(getattr(layer.mlp,'selected_indices',torch.empty(0,dtype=torch.int32)).tolist());model.model.layers[i].mlp=layer.mlp
        del restored,saved
        if history and membership_hash(memberships)!=history[-1]['state_after']:raise ValueError('Round checkpoint membership mismatch')
        emit(event='resume_current_student',completed_round=completed,state=membership_hash(memberships))
    for round_number in range(completed+1,settings.rounds+1):
        state_before=membership_hash(memberships);scheduled=settings.savings*round_number/settings.rounds
        emit(event='recompute_whole_student_importance',round=round_number,rounds=settings.rounds,scheduled_saving=scheduled,state=state_before)
        with torch.enable_grad():scores,metadata=rescore(model,originals,guide,factors,memberships,emit,bits=settings.bits)
        metadata.update(round=round_number,state=state_before,scheduled_saving=scheduled)
        new_memberships,selection,scan=select_increment(scores,memberships,tables,b0,scheduled,settings.tolerance)
        if any(not old.issubset(new) for old,new in zip(memberships,new_memberships)):raise AssertionError('Non-nested quantization mask')
        if save_scores:save_scores(round_number,scores,metadata,scan)
        for i,(old,new) in enumerate(zip(memberships,new_memberships)):
            if old==new:continue
            source=originals[i].to(device)
            try:model.model.layers[i].mlp=MixedMLP151(source,sorted(new),64,bits=settings.bits)
            finally:source.cpu()
        memberships=new_memberships
        actual=sections(model)['total_bytes']
        if actual!=selection['bytes']:raise AssertionError('Current packed bytes disagree with scheduled scan')
        kl=choice_kl(model,guide,teacher)
        record=dict(round=round_number,scheduled_saving=scheduled,actual_saving=1-actual/b0,bytes=actual,added_count=selection['added_count'],
            uniform_count=selection['uniform_count'],counts=[len(ids) for ids in memberships],state_before=state_before,state_after=membership_hash(memberships),teacher_choice_kl=kl,
            current_fit_gold_margin=metadata['mean_gold_margin'],gradient_sha256=metadata['gradient_sha256'],normalization=metadata['normalization'])
        history.append(record)
        if save_round:save_round(round_number,model,record,dict(settings=asdict(settings),before=before,initial_kl=initial_kl,completed_round=round_number,history=history))
        emit(event='quantization_round_committed',**record)
        del scores,metadata,scan
    inputs=fit_inputs(model,guide,emit);rows=[];members=[]
    for i,ids in enumerate(memberships):
        source=originals[i].to(device)
        try:error=output_error(model.model.layers[i].mlp,source,inputs[i],device)
        finally:source.cpu()
        row=dict(layer=i,initial_lowbit_count=0,first_round_lowbit_count=history[0]['counts'][i],lowbit_count=len(ids),bf16_count=originals[i].up_proj.out_features-len(ids),bits=settings.bits,bytes=int(tables[i][len(ids)]),**error)
        rows.append(row);members.append(dict(layer=i,indices=sorted(ids)))
        if save_layer:save_layer(i,row,sorted(ids))
    after=sections(model);saving=1-after['total_bytes']/b0
    if not settings.savings<=saving<=settings.savings+settings.tolerance:raise AssertionError('Final whole-model saving mismatch')
    final_kl=choice_kl(model,guide,teacher)
    if abs(final_kl-history[-1]['teacher_choice_kl'])>1e-7:raise AssertionError('Final KL disagrees with committed state')
    return dict(algorithm=algorithm(settings.bits),settings=asdict(settings),before=before,after=after,actual_savings=saving,
        quality_accepted=all(row['relative_error']<=settings.mlp_max_output_error for row in rows),layers=rows,memberships=members,
        initial_kl=initial_kl,final_kl=final_kl,rounds=history,importance_refreshes=len(history),soft_bounds=False,seconds=time.perf_counter()-start)
