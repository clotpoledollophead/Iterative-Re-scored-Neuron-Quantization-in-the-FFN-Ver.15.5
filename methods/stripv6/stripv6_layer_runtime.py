"""STRIPv6 with fixed numeric layer order and one projection per pruning round."""
import re

import methods.stripv6.stripv6_runtime as v6
from methods.stripv4.stripv4_runtime import TARGETS, evaluate, log_record
from core.strip_common import make_logger as structured_logger


def forward_key(name):
    match = re.search(r'(?:^|\.)layers\.(\d+)\.', name)
    kind = name.rsplit('.', 1)[-1]
    if not match or kind not in TARGETS:
        raise ValueError(f'Cannot determine layer/projection order for {name!r}')
    return int(match[1]), TARGETS.index(kind)


def prepare(args):
    v6.prepare(args)
    if getattr(args, 'stripv6_layer_prompt_only', False) and 'lora' in args.stripv6_bases:
        raise ValueError('Pure prompt evaluation has no LoRA-aligned basis')
    if args.max_eval_samples is not None:
        raise ValueError('stripv6_layer requires the complete labeled evaluation split')


def make_logger(args):
    return structured_logger(args, mode='stripv6_layer')


def run(model, guide_loader, eval_loader, args, logger, **kwargs):
    return v6.run(model, guide_loader, eval_loader, args, logger, layer_order=True, **kwargs)
