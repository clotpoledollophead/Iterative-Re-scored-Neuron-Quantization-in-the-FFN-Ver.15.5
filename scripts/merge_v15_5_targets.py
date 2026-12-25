"""Merge finished targets from side runs into the main v15.5 campaign run (the main run must not be running).

For every complete target (all 8 eval tasks, audit passing) in each --source run, copy under the main run's names:
outputs dir (without checkpoints), npz_artifacts store, audit json, data manifest; then add the status.json row.
GPU-side originals are kept. status.json is backed up first. Targets the main run already has are skipped.

  python scripts/merge_v15_5_targets.py --main RUN --source RUN_A RUN_B ...
"""
import argparse,json,shutil,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];F='stripv15_5_1bit';M='Qwen3-4B'
TASKS={'arcc','arce','boolq','hellaswag','obqa','piqa','siqa','winogrande'}
def summ(r):return ROOT/'logs/summaries'/F/M/r
def art(r):return ROOT/'npz_artifacts'/F/M/r
def out(r,task,ratio):return ROOT/'outputs'/F/M/task/f'save_{ratio:g}'/f'{r}_{task}_save_{ratio:g}'
def audit_ok(path):
    if not path.exists():return False
    r=json.loads(path.read_text())
    return all(r['checks'].values()) and all(bool(r.get(k)) for k in ('final_memberships_match','layer_membership_files_match','final_saving_in_window','checkpoint_reload_verified','serialized_budget_met'))
def main():
    p=argparse.ArgumentParser();p.add_argument('--main',required=True);p.add_argument('--source',nargs='+',required=True);a=p.parse_args()
    sp=summ(a.main)/'status.json';state=json.loads(sp.read_text())
    if state.get('status') not in ('complete','failed','stopped_for_merge') and state.get('status')!='merging':
        print('warning: main status is',state.get('status'),'- make sure the main process is stopped')
    shutil.copy2(sp,summ(a.main)/f'status.before_merge_{time.strftime("%Y%m%d_%H%M%S")}.json')
    merged=[]
    for src in a.source:
        s=json.loads((summ(src)/'status.json').read_text())
        for key,row in s['models'].items():
            task,ratio=key.split('/');ratio=float(ratio)
            if state['models'].get(key,{}).get('status')=='complete':print('skip (main has it)',key,src);continue
            if row.get('status')!='complete' or set(row.get('datasets',{}))!=TASKS:print('skip (incomplete)',key,src,row.get('status'));continue
            aud=art(src)/'audit'/f'{task}_save_{ratio:g}.json'
            if not audit_ok(aud):print('skip (audit not passing)',key,src);continue
            dst=out(a.main,task,ratio)
            if dst.exists():shutil.rmtree(dst)   # leftovers of an unfinished main-run attempt
            shutil.copytree(out(src,task,ratio),dst,ignore=shutil.ignore_patterns('model.pt','latest_round.pt','*.tmp'))
            name=f'{a.main}_{task}_save_{ratio:g}';origin=f'{src}_{task}_save_{ratio:g}'
            m=json.loads((dst/'metrics.json').read_text());m.update(run=name,merged_from=origin);(dst/'metrics.json').write_text(json.dumps(m,indent=2))
            (dst/'MERGED_FROM.txt').write_text(f'Copied {time.strftime("%Y-%m-%d %H:%M:%S")} from outputs/{F}/{M}/{task}/save_{ratio:g}/{origin} (identical code/config, other GPU).\n')
            store=art(a.main)/task/f'save_{ratio:g}'
            if store.exists():shutil.rmtree(store)
            shutil.copytree(art(src)/task/f'save_{ratio:g}',store)
            (art(a.main)/'audit').mkdir(parents=True,exist_ok=True);shutil.copy2(aud,art(a.main)/'audit'/aud.name)
            man=summ(a.main)/task/'data_manifest.json'
            if not man.exists():man.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(summ(src)/task/'data_manifest.json',man)
            state['models'][key]=dict(row,run=name,merged_from=origin);state.setdefault('merged_targets',{})[key]=src
            merged.append(key);print('merged',key,'from',src,'kl',round(row.get('final_kl') or 0,3))
    sp.write_text(json.dumps(state,indent=2));print('merged',len(merged),'targets')
if __name__=='__main__':main()
