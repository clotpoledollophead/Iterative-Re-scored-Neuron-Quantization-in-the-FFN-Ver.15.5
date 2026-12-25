"""Canonical STRIPv12 output paths."""
from pathlib import Path


def task_dir(root, model, task, mode, run):
    return Path(root)/'stripv12'/model.split('/')[-1]/task/mode/run


def summary_dir(model, run):
    return Path('logs/summaries/stripv12')/model.split('/')[-1]/run
