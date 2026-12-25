"""Delete model.pt of STRIPv15.5 targets that are fully evaluated AND passed the campaign audit (disk-space policy).

A checkpoint is removed only when: status.json marks the target complete with all 8 evaluation tasks,
and npz_artifacts/.../audit/<task>_save_<r>.json (from audit_v15_5_run.py) reports every check passing.
Metrics, predictions, neuron maps, per-round scores and memberships are kept, so the model can be rebuilt.
Every deletion is appended to logs/summaries/<family>/Qwen3-4B/<run>/deleted_checkpoints.jsonl.
"""
import argparse,json,time
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
TASKS=['arcc','arce','boolq','hellaswag','obqa','piqa','siqa','winogrande']

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--family',default='stripv15_5_1bit');args=p.parse_args()
    summary=ROOT/'logs/summaries'/args.family/'Qwen3-4B'/args.run;audit=ROOT/'npz_artifacts'/args.family/'Qwen3-4B'/args.run/'audit'
    state=json.loads((summary/'status.json').read_text())
    for key,row in state['models'].items():
        task,ratio=key.split('/');ratio=float(ratio)
        ckpt=ROOT/'outputs'/args.family/'Qwen3-4B'/task/f'save_{ratio:g}'/f'{args.run}_{task}_save_{ratio:g}'/'model.pt'
        if not ckpt.exists():continue
        if row.get('status')!='complete' or set(row.get('datasets',{}))!=set(TASKS):continue
        path=audit/f'{task}_save_{ratio:g}.json'
        if not path.exists():continue
        r=json.loads(path.read_text())
        ok=all(r['checks'].values()) and all(bool(r.get(k)) for k in ('final_memberships_match','layer_membership_files_match','final_saving_in_window','checkpoint_reload_verified','serialized_budget_met'))
        if not ok:print('keep (audit not passing)',key);continue
        size=ckpt.stat().st_size;ckpt.unlink()
        with (summary/'deleted_checkpoints.jsonl').open('a') as f:
            f.write(json.dumps(dict(target=key,path=str(ckpt.relative_to(ROOT)),bytes=size,time=time.strftime('%Y-%m-%d %H:%M:%S')))+'\n')
        print('deleted',ckpt,size)

if __name__=='__main__':main()
