"""Post-hoc audit of a STRIPv15.5 campaign from its saved per-round artifacts (method code untouched).

For every target (task, saving) with at least one committed round it rebuilds the complete membership
history from round_XX/uniform_count_selection.npz and checks, per round:
  - the recorded state_before / state_after membership hashes match the rebuilt memberships
  - each round's additions follow the selection rule (lowest current score among still-BF16 neurons, index ties)
  - one common count in every layer, nested masks, bytes equal the exact storage scan, saving inside [rho_t, rho_t+0.005]
and, when the target is finished, that the rebuilt final memberships equal compression.json / layer_i_membership.npz,
plus the run's own reload / serialized-budget verification flags.
It also records the method analysis from the audit: score composition (base / spectral / direct), how far the fresh
selections depart from a static round-1 ranking, and whether dropping `direct` would change the additions.
Accuracy comes from the run's status.json. Neuron maps are produced by neuron_maps_v15_5.py.

Outputs: npz_artifacts/<family>/Qwen3-4B/<run>/audit/<task>_save_<r>.json, figures, and docs/reports/<run>_audit.md.
Safe to rerun at any time; finished targets are cached.
"""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent.parent
TASKS=['arcc','arce','boolq','hellaswag','obqa','piqa','siqa','winogrande']
TOL=.005

def mhash(memberships):
    return hashlib.sha256(json.dumps([sorted(ids) for ids in memberships],separators=(',',':')).encode()).hexdigest()

def jac(a,b):
    a,b=set(a),set(b);return len(a&b)/max(len(a|b),1)

def lowest(score,exclude,n):
    elig=np.array([j for j in range(len(score)) if j not in exclude],dtype=np.int64)
    return elig[np.lexsort((elig,score[elig]))][:n]

def audit_target(store,dest,row,ratio,rounds_total):
    rounds=sorted(store.glob('round_*/commit.json'))
    if not rounds:return None
    members=None;static=None;checks=dict(hash=True,rule=True,uniform=True,nested=True,bytes=True,window=True,chain=True)
    out=[];prev_after=None;failures=[]
    for path in rounds:
        rdir=path.parent;t=int(rdir.name.split('_')[1]);commit=json.loads(path.read_text())
        scan=np.load(rdir/'uniform_count_selection.npz');saved=torch.load(rdir/'current_importance.pt',weights_only=False)
        scores=saved['scores'];layers=len(scores);width=len(scores[0]['score'])
        if members is None:members=[set() for _ in range(layers)]
        if static is None:static=[s['score'].double().numpy() for s in scores]
        if mhash(members)!=commit['state_before']:checks['hash']=False;failures.append(f'round {t}: state_before hash')
        if prev_after is not None and commit['state_before']!=prev_after:checks['chain']=False;failures.append(f'round {t}: chain')
        k=commit['uniform_count'];k_prev=len(members[0]);inc=k-k_prev
        new=[];comp=[];j_inc=[];j_cum=[];j_nodirect=[];rule_ok=True
        for i,s in enumerate(scores):
            order=scan[f'layer_{i}_remaining_order'];score=s['score'].double().numpy()
            expected=lowest(score,members[i],len(order))
            if not np.array_equal(order,expected):rule_ok=False
            added=set(map(int,order[:inc]));n=members[i]|added
            if not members[i]<=n:checks['nested']=False
            new.append(n)
            elig=np.array(sorted(set(range(width))-members[i]))
            parts=dict(base=s['base'].double().numpy()[elig],direct=s['direct'].double().numpy()[elig])
            parts['spectral']=score[elig]-parts['base']-parts['direct'];total=sum(v.sum() for v in parts.values())
            comp.append({k2:float(v.sum()/total) for k2,v in parts.items()})
            j_inc.append(jac(added,lowest(static[i],members[i],inc)) if inc else 1.)
            j_cum.append(jac(n,lowest(static[i],set(),k)))
            j_nodirect.append(jac(added,lowest(score-s['direct'].double().numpy(),members[i],inc)) if inc else 1.)
        if not rule_ok:checks['rule']=False;failures.append(f'round {t}: selection rule')
        if len({len(x) for x in new})!=1 or len(new[0])!=k:checks['uniform']=False;failures.append(f'round {t}: counts')
        if mhash(new)!=commit['state_after']:checks['hash']=False;failures.append(f'round {t}: state_after hash')
        curve=scan['uniform_storage_scan']
        if int(curve[k])!=commit['bytes']:checks['bytes']=False;failures.append(f'round {t}: bytes vs scan')
        if not commit['scheduled_saving']<=commit['actual_saving']<=commit['scheduled_saving']+TOL:checks['window']=False;failures.append(f'round {t}: saving window')
        out.append(dict(round=t,uniform_count=k,added_per_layer=inc,scheduled_saving=commit['scheduled_saving'],actual_saving=commit['actual_saving'],
            kl=commit['teacher_choice_kl'],gold_margin=commit['current_fit_gold_margin'],
            composition={k2:float(np.mean([c[k2] for c in comp])) for k2 in comp[0]},
            jaccard_added_vs_static=float(np.mean(j_inc)),jaccard_cumulative_vs_static=float(np.mean(j_cum)),
            jaccard_cumulative_vs_static_min_layer=float(np.min(j_cum)),jaccard_added_without_direct=float(np.mean(j_nodirect))))
        members=new;prev_after=commit['state_after']
    result=dict(rounds_committed=len(out),rounds_total=rounds_total,rounds=out,checks=checks,failures=failures)
    comp_path=dest/'compression.json' if dest else None
    if comp_path and comp_path.exists():
        c=json.loads(comp_path.read_text())
        final={r['layer']:set(r['indices']) for r in c['memberships']}
        result['final_memberships_match']=all(final[i]==members[i] for i in range(len(members)))
        saved_npz=all(set(np.load(store/f'layer_{i}_membership.npz')['indices'].tolist())==members[i] for i in range(len(members)) if (store/f'layer_{i}_membership.npz').exists())
        result['layer_membership_files_match']=saved_npz
        result['final_saving']=c['actual_savings'];result['final_saving_in_window']=ratio<=c['actual_savings']<=ratio+TOL
        result['quality_accepted']=c['quality_accepted'];result['initial_kl']=c['initial_kl'];result['final_kl']=c['final_kl'];result['seconds']=c.get('seconds')
    if row:
        for key in ('checkpoint_reload_verified','reload_verification','reloaded_kl','serialized_savings','serialized_budget_met','status'):
            if key in row:result[key]=row[key]
    return result

def passed(r):
    ok=all(r['checks'].values())
    for key in ('final_memberships_match','layer_membership_files_match','final_saving_in_window','checkpoint_reload_verified','serialized_budget_met'):
        if key in r:ok=ok and bool(r[key])
    return ok

def figures(results,fig_dir):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig_dir.mkdir(parents=True,exist_ok=True);paths={}
    savings=sorted({r for (_,r) in results})
    colors=['#2a6fdb','#d9822b','#3a9e5f','#c23b6e','#7a5cc7','#8c6d31','#1f9fb4','#5f6b7a']
    for key,label,name in [('jaccard_added_vs_static','Jaccard of neurons added this round vs static ranking','added'),
                           ('jaccard_cumulative_vs_static','Jaccard of all compressed neurons vs static ranking','cumulative'),
                           ('kl','Teacher-choice KL','kl')]:
        fig,axes=plt.subplots(1,len(savings),figsize=(4.2*len(savings),3.6),sharey=True,squeeze=False)
        for ax,ratio in zip(axes[0],savings):
            for c,task in zip(colors,TASKS):
                r=results.get((task,ratio))
                if not r:continue
                x=[q['round'] for q in r['rounds']];y=[q[key] for q in r['rounds']]
                ax.plot(x,y,'-',color=c,lw=1.8,label=task)
            ax.set_title(f'saving {ratio:g}',fontsize=10);ax.set_xlabel('Round');ax.grid(alpha=.3);ax.spines[['top','right']].set_visible(False)
            if key!='kl':ax.set_ylim(0,1.02)
        # One legend for the whole figure, covering every task present in any panel.
        handles={}
        for ax in axes[0]:
            for h,l in zip(*ax.get_legend_handles_labels()):handles.setdefault(l,h)
        order=[t for t in TASKS if t in handles]
        axes[0][0].set_ylabel(label,fontsize=9)
        fig.legend([handles[t] for t in order],order,fontsize=8,frameon=False,loc='upper center',ncol=len(order),bbox_to_anchor=(.5,1.0))
        fig.tight_layout(rect=(0,0,1,.92));p=fig_dir/f'{name}.png';fig.savefig(p,dpi=120);plt.close(fig);paths[name]=p
    return paths

def fmt(v,n=4):
    return '' if v is None or v=='' else (f'{v:.{n}f}' if isinstance(v,float) else str(v))

COMBINE='audit_combine.json'   # in logs/summaries/<family>/Qwen3-4B/<main run>/: {"runs": [side runs merged into this report]}

def gpu_label(run):
    import re
    m=re.search(r'_gpu(\d)\w*?_\d{4}(\d\d)(\d\d)_(\d{4})',run)
    return f'GPU{m.group(1)} ({m.group(2)}/{m.group(3)} {m.group(4)[:2]}:{m.group(4)[2:]})' if m else run

def render(title,header,results,models,savings,figs,rel,neuron_lines,source=None):
    """Markdown report. source: optional {(task,ratio): run} shown as an extra column in the audit-checks table."""
    rc=' Run |' if source else '';rs=' --- |' if source else ''
    L=[f'# {title}','',*header,'',
       'Generated by `scripts/audit_v15_5_run.py` from the run\'s saved per-round artifacts; method code is unchanged. '
       'The single-target real-model implementation audit is `docs/reports/audit_v15_5_arcc_0.4_20261221_1545.md`.','',
       '## Audit checks per target','',
       'Per round: membership hashes rebuilt from saved rankings equal the recorded state hashes; additions follow the selection rule (lowest current score among still-BF16 neurons, ties by index); one common count in all layers; nested masks; bytes equal the exact storage scan; saving inside the scheduled window. When finished: final memberships equal compression.json and the per-layer membership files; final and serialized savings within target; packed checkpoint reload verified by the run.','',
       '| Task | Saving |'+rc+' Rounds | Per-round checks | Final memberships | Saving | Serialized saving | Reload verified | Result |','| --- | --- |'+rs+' --- | --- | --- | --- | --- | --- | --- |']
    for task in TASKS:
        for ratio in savings:
            r=results.get((task,ratio))
            if not r:continue
            L.append(f"| {task} | {ratio:g} |{(' '+gpu_label(source[(task,ratio)])+' |') if source else ''} {r['rounds_committed']}/{r['rounds_total']} | {'pass' if all(r['checks'].values()) else 'FAIL: '+'; '.join(r['failures'][:3])} | "
                     f"{fmt(r.get('final_memberships_match'))} | {fmt(r.get('final_saving'))} | {fmt(r.get('serialized_savings'))} | {fmt(r.get('checkpoint_reload_verified'))} | "
                     f"{'PASS' if passed(r) and r.get('status')=='complete' else ('FAIL' if not passed(r) else 'in progress')} |")
    L+=['','## Accuracy','','Official evaluation, zero-shot. Rows are calibration task and requested saving; columns are evaluation tasks; the diagonal entry is the target task. `acc` shown; `acc_norm` is in the next table where available.','',
        '| Calibration | Saving | '+' | '.join(TASKS)+' | Mean |','| --- | --- |'+' --- |'*(len(TASKS)+1)]
    for task in TASKS:
        for ratio in savings:
            row=models.get(f'{task}/{ratio}')
            if not row or not row.get('datasets'):continue
            vals=[row['datasets'].get(t,{}).get('acc') for t in TASKS]
            cells=[(f'**{v:.4f}**' if t==task else f'{v:.4f}') if v is not None else '' for t,v in zip(TASKS,vals)]
            done=[v for v in vals if v is not None]
            L.append(f"| {task} | {ratio:g} | "+' | '.join(cells)+f" | {np.mean(done):.4f}{'' if len(done)==len(TASKS) else ' (partial)'} |")
    norm_tasks=['arcc','arce','hellaswag','obqa','piqa']
    L+=['','| Calibration | Saving | '+' | '.join(t+' acc_norm' for t in norm_tasks)+' |','| --- | --- |'+' --- |'*len(norm_tasks)]
    for task in TASKS:
        for ratio in savings:
            row=models.get(f'{task}/{ratio}')
            if not row or not row.get('datasets'):continue
            L.append(f"| {task} | {ratio:g} | "+' | '.join(fmt(row['datasets'].get(t,{}).get('acc_norm')) for t in norm_tasks)+' |')
    L+=['','## Compression diagnostics','','| Task | Saving | Neurons / layer | Initial KL | Final KL | Quality (MLP rel. error ≤ 0.05) | Compression time (h) |','| --- | --- | --- | --- | --- | --- | --- |']
    for task in TASKS:
        for ratio in savings:
            r=results.get((task,ratio))
            if not r:continue
            last=r['rounds'][-1]
            L.append(f"| {task} | {ratio:g} | {last['uniform_count']} | {fmt(r.get('initial_kl'))} | {fmt(last['kl'])} | {fmt(r.get('quality_accepted'))} | {fmt(r['seconds']/3600,2) if r.get('seconds') else ''} |")
    L+=['','## Does the per-round refresh change the selection?','',
        'Static ranking = round-1 scores (original model), never refreshed. Values are means over layers at the last committed round.','',
        '| Task | Saving | Jaccard added (last round) vs static | Jaccard cumulative vs static (min layer) | Score share base / spectral / direct | Jaccard added without `direct` (min over rounds) |','| --- | --- | --- | --- | --- | --- |']
    for task in TASKS:
        for ratio in savings:
            r=results.get((task,ratio))
            if not r:continue
            last=r['rounds'][-1];c=last['composition']
            L.append(f"| {task} | {ratio:g} | {last['jaccard_added_vs_static']:.3f} | {last['jaccard_cumulative_vs_static']:.3f} ({last['jaccard_cumulative_vs_static_min_layer']:.3f}) | "
                     f"{c['base']:.3f} / {c['spectral']:.3f} / {c['direct']:.5f} | {min(q['jaccard_added_without_direct'] for q in r['rounds']):.4f} |")
    L+=['',f"![Added neurons vs static]({rel(figs['added'])})",'',f"![Cumulative vs static]({rel(figs['cumulative'])})",'',f"![Teacher-choice KL]({rel(figs['kl'])})",'',
        '## Neuron maps','',*neuron_lines]
    return L

def overlap_lines(ov):
    return [f"- Saving {ratio}: {len(o['tasks'])} tasks; neurons compressed by all tasks {o['neurons_compressed_by_all']:,}, by any task {o['neurons_compressed_by_any']:,} of {o['neurons_total']:,}." for ratio,o in ov.items()]

def combined(main_run,family):
    """One report for the main run plus every side run listed in its audit_combine.json, written to <main run>_audit.md.
    Each target comes from the first run (main first) where it is complete; otherwise from the run with the most committed rounds."""
    base=ROOT/'logs/summaries'/family/'Qwen3-4B';arts=ROOT/'npz_artifacts'/family/'Qwen3-4B'
    runs=[main_run]+json.loads((base/main_run/COMBINE).read_text())['runs']
    states={r:json.loads((base/r/'status.json').read_text()) for r in runs if (base/r/'status.json').exists()}
    results={};models={};source={};savings=set()
    for run,state in states.items():
        savings|=set(state['config']['savings'])
        for path in sorted((arts/run/'audit').glob('*_save_*.json')):
            task,ratio=path.stem.split('_save_');key=(task,float(ratio));r=json.loads(path.read_text())
            old=results.get(key);row=state['models'].get(f'{task}/{float(ratio)}',{})
            done=lambda x:x.get('status')=='complete'
            if old is None or (done(r) and not done(old)) or (not done(old) and not done(r) and r['rounds_committed']>old['rounds_committed']):
                results[key]=r;source[key]=(row.get('merged_from') or run).removesuffix(f'_{task}_save_{float(ratio):g}')
                if row.get('datasets'):models[f'{task}/{float(ratio)}']=row
                else:models.pop(f'{task}/{float(ratio)}',None)
    if not results:return
    savings=sorted(savings);name=main_run+'_audit_all'
    figs=figures(results,ROOT/'docs/reports/figures'/name);rel=lambda q:Path('figures')/name/q.name
    # cross-task neuron overlap over every finished target, wherever it ran
    import neuron_maps_v15_5 as nm
    masks={}
    for (task,ratio),run in source.items():
        if results[(task,ratio)].get('status')!='complete':continue
        for cand in (run,main_run):
            f=ROOT/'outputs'/family/'Qwen3-4B'/task/f'save_{ratio:g}'/f'{cand}_{task}_save_{ratio:g}'/'neuron_map.npz'
            if f.exists():masks.setdefault(ratio,{})[task]=np.load(f)['lowbit_mask'];break
    ov=nm.cross_task(base/main_run/'neuron_maps_all',masks,1 if family.endswith('1bit') else 2)
    cfg=states[main_run]['config']
    header=[f"Merged report for one campaign: bits {cfg['bits']}, {cfg['rounds']} rounds per target, {cfg['tokens_per_task']} calibration tokens per task. "
            'Targets were split across GPUs; each run uses the same code, config and data. The Run column says where each target ran.','',
            '| Run | GPU | Status | Targets here |','| --- | --- | --- | --- |']
    for run,state in states.items():
        mine=[f'{t} {r:g}' for (t,r),s in sorted(source.items()) if s==run]
        header.append(f"| `{run}` | {gpu_label(run)} | {state['status']} | {', '.join(mine) if mine else '— (merged into GPU0)'} |")
    header+=['',f"Targets audited: {len(results)} of {len(cfg['tasks'])*len(savings)}; complete: {sum(r.get('status')=='complete' for r in results.values())}; failures: {sum(not passed(r) for r in results.values())}."]
    neuron=[f"Per model: `outputs/{family}/Qwen3-4B/<task>/save_<r>/<run>_<task>_save_<r>/neuron_map.png` (black = 1-bit neuron, white = BF16), where `<run>` is the run in the audit table "
            f"(targets merged into the GPU0 run are also under the GPU0 run name). Cross-task agreement and Jaccard per saving, over all finished targets: `logs/summaries/{family}/Qwen3-4B/{main_run}/neuron_maps_all/`.",'',*overlap_lines(ov),'']
    L=render(f'STRIPv15.5 campaign audit and accuracy (all GPUs): {main_run}',header,results,models,savings,figs,rel,neuron,source)
    report=ROOT/'docs/reports'/(main_run+'_audit.md');report.write_text('\n'.join(L)+'\n')
    print('combined report:',len(results),'targets from',len(states),'runs ->',report)

def combined_owner(run,family):
    """The main run whose combined report includes `run` (itself if it has a combine file), or None."""
    base=ROOT/'logs/summaries'/family/'Qwen3-4B'
    if (base/run/COMBINE).exists():return run
    for f in base.glob(f'*/{COMBINE}'):
        if run in json.loads(f.read_text())['runs']:return f.parent.name
    return None

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--family',default='stripv15_5_1bit');args=p.parse_args()
    summary=ROOT/'logs/summaries'/args.family/'Qwen3-4B'/args.run;artifacts=ROOT/'npz_artifacts'/args.family/'Qwen3-4B'/args.run
    state=json.loads((summary/'status.json').read_text());cfg=state['config'];rounds_total=cfg['rounds']
    cache=artifacts/'audit';cache.mkdir(parents=True,exist_ok=True);results={}
    for task in cfg['tasks']:
        for ratio in cfg['savings']:
            store=artifacts/task/f'save_{ratio:g}'
            if not store.exists():continue
            row=state['models'].get(f'{task}/{ratio}',{})
            dest=ROOT/'outputs'/args.family/'Qwen3-4B'/task/f'save_{ratio:g}'/f'{args.run}_{task}_save_{ratio:g}'
            cached=cache/f'{task}_save_{ratio:g}.json'
            if cached.exists() and row.get('status')=='complete':
                r=json.loads(cached.read_text())
                if r.get('status')=='complete':results[(task,ratio)]=r;continue
            r=audit_target(store,dest,row,ratio,rounds_total)
            if r is None:continue
            cached.write_text(json.dumps(r,indent=1));results[(task,ratio)]=r
    if not results:print('nothing to audit yet');return
    fig_dir=ROOT/'docs/reports/figures'/(args.run+'_audit');figs=figures(results,fig_dir)
    print('audited',len(results),'targets; failures:',sum(not passed(r) for r in results.values()))
    owner=combined_owner(args.run,args.family)
    if owner:combined(owner,args.family);return   # one merged report instead of one per run
    rel=lambda q:Path('figures')/(args.run+'_audit')/q.name
    header=[f"Run status: {state['status']}. Bits: {cfg['bits']}. Rounds per target: {rounds_total}. Calibration tokens per task: {cfg['tokens_per_task']}. {gpu_label(args.run)}."]
    neuron=[f"Per model: `outputs/{args.family}/Qwen3-4B/<task>/save_<r>/{args.run}_<task>_save_<r>/neuron_map.png` (black = 1-bit neuron, white = BF16). "
            f"Cross-task agreement and Jaccard per saving: `logs/summaries/{args.family}/Qwen3-4B/{args.run}/neuron_maps/`.",'']
    ov=summary/'neuron_maps'/'overlap.json'
    if ov.exists():neuron+=overlap_lines(json.loads(ov.read_text()))
    L=render(f'STRIPv15.5 campaign audit and accuracy: {args.run}',header,results,state['models'],cfg['savings'],figs,rel,neuron)
    report=ROOT/'docs/reports'/(args.run+'_audit.md');report.write_text('\n'.join(L)+'\n');print('->',report)

if __name__=='__main__':main()
