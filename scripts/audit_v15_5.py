"""Real-model (Qwen3-4B) audit of the STRIPv15.5 implementation on one GPU.

Checks that the bundled unit tests (tiny 2-layer model) cannot establish:
  A  original-state gradients/relevance identical to the V15.1 teacher path
  B  per-round: fresh scores, common count, nested masks, exact bytes, KL,
     score-term composition, and how far fresh selections depart from a
     static original-teacher ranking (the point of the version)
  C  gated-activation capture order in mixed MLPs (explicit recomputation)
  D  packed-branch input gradients vs. a dequantized-BF16 reference model
  E  determinism of a repeated measurement on the same packed state
Nothing here changes method code; results go to logs/audit/stripv15_5/<run>/.
"""
import argparse,copy,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer,set_seed
from methods.stripv14.evaluation import CACHE
from methods.stripv14.runtime import sections
from methods.stripv15.runtime import savings_table
from methods.stripv15_1.runtime import MixedMLP151
from methods.stripv15_1.deu import teacher_statistics as v151_statistics
from methods.stripv15_2.runtime import choice_kl
from methods.stripv15_5.data import prepare
from methods.stripv15_5.scoring import decompose,original_targets,current_statistics,rescore
from methods.stripv15_5.runtime import select_increment,membership_hash
from core.lowbit import PackedLowBitLinear

ROOT=Path(__file__).resolve().parent.parent

def log(out,**event):
    event['time']=time.strftime('%Y-%m-%d %H:%M:%S');print(json.dumps(event),flush=True)
    with (out/'audit.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')

def jaccard(a,b):
    a,b=set(a),set(b);return len(a&b)/max(len(a|b),1)

def rel(a,b):
    a=a.double();b=b.double();return float((a-b).norm()/b.norm().clamp_min(1e-30))

def lowest(score,exclude,n):
    eligible=np.array([j for j in range(len(score)) if j not in exclude],dtype=np.int64)
    values=score[eligible].numpy();return set(map(int,eligible[np.lexsort((eligible,values))][:n]))

class DequantLinear(nn.Module):
    def __init__(self,packed,dtype):
        super().__init__();self.register_buffer('w',packed.weight(dtype))
    def forward(self,x):return F.linear(x,self.w)

def swap_packed(model,dtype):
    swapped=[]
    for name,module in list(model.named_modules()):
        for child_name,child in list(module.named_children()):
            if isinstance(child,PackedLowBitLinear):
                setattr(module,child_name,DequantLinear(child,dtype));swapped.append((module,child_name,child))
    return swapped

def unswap(swapped):
    for module,name,child in swapped:setattr(module,name,child)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--task',default='arcc');p.add_argument('--saving',type=float,default=.4)
    p.add_argument('--rounds',type=int,default=32,help='schedule length (as in V15.5)')
    p.add_argument('--execute-rounds',type=int,default=8,help='rounds actually executed in the audit')
    p.add_argument('--bits',type=int,default=1);p.add_argument('--run',default='audit_'+time.strftime('%Y%m%d_%H%M'))
    args=p.parse_args()
    import os;os.chdir(ROOT);set_seed(0);torch.set_num_threads(4)
    out=ROOT/'logs/audit/stripv15_5'/args.run;out.mkdir(parents=True,exist_ok=True)
    (out/'config.json').write_text(json.dumps(vars(args),indent=1))
    tok=AutoTokenizer.from_pretrained('Qwen/Qwen3-4B',cache_dir=str(CACHE),local_files_only=True)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    guide,manifest=prepare(tok,args.task,64000,0,64)
    log(out,event='data',fit_options=guide.fit_count,selection_options=len(guide.records)-guide.fit_count)
    model=AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-4B',cache_dir=str(CACHE),local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval().requires_grad_(False)
    model.config.use_cache=False;dev='cuda'
    factors=decompose(model,out/'svd',128,0)
    teacher=original_targets(model,guide)

    # ---- A: original-state equivalence with V15.1 -------------------------------------------
    t=time.perf_counter()
    old,_=v151_statistics(model,guide,factors)
    t_old=time.perf_counter()-t;t=time.perf_counter()
    fresh,meta0=current_statistics(model,guide,factors)
    t_new=time.perf_counter()-t
    A=[]
    for i,(a,b) in enumerate(zip(old,fresh)):
        gb=torch.cat(b['gradients'])
        A.append(dict(layer=i,grad_exact=bool(torch.equal(a['gradients'],gb)),grad_rel=rel(gb,a['gradients']),
            relevance_exact=bool(torch.equal(a['relevance'],b['relevance'])),relevance_rel=rel(b['relevance'],a['relevance'])))
    log(out,event='A_original_equivalence',all_grad_exact=all(r['grad_exact'] for r in A),all_relevance_exact=all(r['relevance_exact'] for r in A),
        max_grad_rel=max(r['grad_rel'] for r in A),max_relevance_rel=max(r['relevance_rel'] for r in A),
        seconds_v151=round(t_old),seconds_v155_measure=round(t_new),mean_gold_margin=meta0['mean_gold_margin'])
    (out/'A_original_equivalence.json').write_text(json.dumps(A,indent=1))
    del old,fresh

    # ---- B: executed rounds -------------------------------------------------------------------
    before=sections(model);b0=before['total_bytes']
    originals=[copy.deepcopy(l.mlp).cpu() for l in model.model.layers]
    tables=[]
    for s in originals:
        o=sum(t.numel()*t.element_size() for t in s.state_dict().values())
        tables.append(np.asarray([o-sv+4*k for k,sv in enumerate(savings_table(s,64,bits=args.bits))],dtype=np.int64))
    memberships=[set() for _ in originals];static=None;rounds=[];kl0=choice_kl(model,guide,teacher)
    log(out,event='B_start',bytes=b0,initial_kl=kl0)
    for r in range(1,args.execute_rounds+1):
        sched=args.saving*r/args.rounds;t=time.perf_counter();state=membership_hash(memberships)
        with torch.enable_grad():scores,meta=rescore(model,originals,guide,factors,memberships,bits=args.bits)
        t_score=time.perf_counter()-t
        if static is None:static=[s['score'].clone() for s in scores]
        new,sel,scan=select_increment(scores,memberships,tables,b0,sched,.005)
        k=sel['uniform_count'];inc=k-len(memberships[0])
        # composition and counterfactual selections on the still-BF16 candidates
        comp=[];jac_static_cum=[];jac_static_inc=[];jac_nodirect=[];jac_basealone=[];rho=[]
        for i,s in enumerate(scores):
            elig=np.array([j for j in range(len(s['score'])) if j not in memberships[i]])
            d=s['spectral'].numel()  # width; hidden factor is applied inside the score
            parts=dict(base=s['base'][elig],spectral=s['score'][elig]-s['base'][elig]-s['direct'][elig],direct=s['direct'][elig])
            tot=sum(v.double().sum() for v in parts.values())
            comp.append({k2:float(v.double().sum()/tot) for k2,v in parts.items()})
            chosen=new[i]-memberships[i]
            jac_static_inc.append(jaccard(chosen,lowest(static[i],memberships[i],inc)))
            jac_static_cum.append(jaccard(new[i],lowest(static[i],set(),k)))
            jac_nodirect.append(jaccard(chosen,lowest(s['score']-s['direct'],memberships[i],inc)))
            jac_basealone.append(jaccard(chosen,lowest(s['base'],memberships[i],inc)))
            a=s['score'][elig].double();b=static[i][elig].double()
            ra=a.argsort().argsort().double();rb=b.argsort().argsort().double()
            rho.append(float(torch.corrcoef(torch.stack([ra,rb]))[0,1]))
        nested=all(o.issubset(n) for o,n in zip(memberships,new));uniform=len({len(x) for x in new})==1
        for i,(o,n) in enumerate(zip(memberships,new)):
            if o!=n:
                src=originals[i].to(dev)
                try:model.model.layers[i].mlp=MixedMLP151(src,sorted(n),64,bits=args.bits)
                finally:src.cpu()
        memberships=new;actual=sections(model)['total_bytes'];kl=choice_kl(model,guide,teacher)
        row=dict(round=r,scheduled=sched,uniform_count=k,added_per_layer=inc,actual_saving=1-actual/b0,bytes_match_scan=actual==sel['bytes'],
            saving_in_window=sched<=1-actual/b0<=sched+.005,nested=nested,uniform=uniform,kl=kl,gold_margin=meta['mean_gold_margin'],
            score_seconds=round(t_score),composition_mean={k2:float(np.mean([c[k2] for c in comp])) for k2 in comp[0]},
            spearman_fresh_vs_static=float(np.mean(rho)),jaccard_increment_vs_static=float(np.mean(jac_static_inc)),
            jaccard_cumulative_vs_static=float(np.mean(jac_static_cum)),jaccard_cumulative_vs_static_min=float(np.min(jac_static_cum)),
            jaccard_increment_without_direct=float(np.mean(jac_nodirect)),jaccard_increment_base_only=float(np.mean(jac_basealone)))
        rounds.append(row);log(out,event='B_round',**row)
        (out/'B_rounds.json').write_text(json.dumps(rounds,indent=1))
        if r==args.execute_rounds:last_scores=scores
        else:del scores

    # ---- C + D: capture order and packed gradients on the mixed state --------------------------
    with torch.enable_grad():records,metaP=current_statistics(model,guide,factors)
    C=[]
    for i in range(0,36,5):
        mlp=model.model.layers[i].mlp;x=torch.cat(records[i]['inputs']).to(dev);g=torch.cat(records[i]['gradients']).to(dev)
        sel=mlp.selected_indices.long();high=torch.ones(mlp.intermediate_size,dtype=torch.bool,device=dev);high[sel]=False;high=high.nonzero().flatten()
        z=torch.empty(len(x),mlp.intermediate_size,device=dev)
        with torch.no_grad():
            z[:,high]=(mlp.act_fn(mlp.bf16_gate(x))*mlp.bf16_up(x)).float()
            z[:,sel]=(mlp.act_fn(mlp.int2_gate(x))*mlp.int2_up(x)).float()
        f={k2:v.to(dev) for k2,v in torch.load(factors[i],weights_only=True).items() if k2 in('u','s','v')}
        ref=((((z@f['v'])*f['s'])*(g@f['u'])).abs().sum(0)/guide.fit_count).cpu()
        # wrong-order control: treat captured order as if it were concatenated [bf16,low]
        zc=torch.cat([z[:,high],z[:,sel]],1)
        wrong=((((zc@f['v'])*f['s'])*(g@f['u'])).abs().sum(0)/guide.fit_count).cpu()
        C.append(dict(layer=i,relevance_rel_err=rel(records[i]['relevance'],ref),wrong_order_rel_err=rel(wrong,ref)))
    log(out,event='C_gated_order',max_rel_err=max(c['relevance_rel_err'] for c in C),min_wrong_order_rel_err=min(c['wrong_order_rel_err'] for c in C))
    (out/'C_gated_order.json').write_text(json.dumps(C,indent=1))
    swapped=swap_packed(model,torch.bfloat16)
    try:
        with torch.enable_grad():recordsR,metaR=current_statistics(model,guide,factors)
    finally:unswap(swapped)
    D=[]
    for i in range(36):
        ga=torch.cat(records[i]['gradients']);gb=torch.cat(recordsR[i]['gradients'])
        cos=float(F.cosine_similarity(ga.double().flatten(),gb.double().flatten(),0))
        D.append(dict(layer=i,grad_rel=rel(ga,gb),grad_cos=cos,relevance_rel=rel(records[i]['relevance'],recordsR[i]['relevance'])))
    log(out,event='D_packed_gradient_vs_dequant_reference',max_grad_rel=max(d['grad_rel'] for d in D),median_grad_rel=float(np.median([d['grad_rel'] for d in D])),
        min_cos=min(d['grad_cos'] for d in D),max_relevance_rel=max(d['relevance_rel'] for d in D),
        likelihood_max_abs_diff=max(abs(a-b) for a,b in zip(metaP['observations'],metaR['observations'])))
    (out/'D_packed_gradient.json').write_text(json.dumps(D,indent=1))
    del recordsR

    # ---- E: determinism ------------------------------------------------------------------------
    with torch.enable_grad():records2,meta2=current_statistics(model,guide,factors)
    same_hash=meta2['gradient_sha256']==metaP['gradient_sha256']
    lik=max(abs(a-b) for a,b in zip(metaP['observations'],meta2['observations']))
    with torch.enable_grad():again,_=rescore(model,originals,guide,factors,memberships,bits=args.bits)
    with torch.enable_grad():again2,_=rescore(model,originals,guide,factors,memberships,bits=args.bits)
    sc_same=all(torch.equal(a['score'],b['score']) for a,b in zip(again,again2))
    log(out,event='E_determinism',gradient_hash_identical=same_hash,likelihood_max_abs_diff=lik,scores_identical=sc_same,
        kl_repeat_diff=abs(choice_kl(model,guide,teacher)-rounds[-1]['kl']))
    log(out,event='done')

if __name__=='__main__':main()
