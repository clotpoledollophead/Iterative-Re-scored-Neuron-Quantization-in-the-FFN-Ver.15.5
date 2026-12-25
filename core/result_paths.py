"""Canonical STRIP paths, including direct Python invocations.

Repository logs always follow logs/<mode>/<model>/<dataset>/<mode>/<run>.
Custom external paths (for example temporary test directories) remain supported.
"""
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def model_name(identifier):
    value=str(identifier).rstrip('/').rsplit('/',1)[-1]
    value=re.sub(r'[^a-zA-Z0-9._-]','_',value)
    if not value or value in ('.','..'):raise ValueError('Cannot derive a model directory name')
    return value


def relative(path,root):
    try:return Path(path).resolve().relative_to(root).parts
    except ValueError:return None


def normalize(args):
    mode=str(args.mode).lower()
    if not mode.startswith('stripv'):return args
    model=model_name(args.model_name_or_path)
    task=getattr(args,'task_name',None) or getattr(args,'dataset_name',None)
    if not task:return args
    version=getattr(args,'version',None) or 'default'
    old_log=getattr(args,'log_dir',None)
    old_output=getattr(args,'output_dir',None)
    run = version
    for value,root in [(old_output,'outputs'),(old_log,'logs')]:
        if value:
            parts=relative(value,ROOT/root)
            if parts and len(parts)>1 and parts[-1] not in ('statistics',model,task,mode,'lora'):
                run=parts[-1]
                break
    for key,value,root in [('log_dir',old_log,'logs'),('output_dir',old_output,'outputs')]:
        if value is None or relative(value,ROOT/root) is not None:
            setattr(args,key,str(ROOT/root/mode/model/task/mode/run))
    if getattr(args,'statistics_dir',None) in (old_output,'outputs/statistics'):
        args.statistics_dir=args.output_dir
    return args
