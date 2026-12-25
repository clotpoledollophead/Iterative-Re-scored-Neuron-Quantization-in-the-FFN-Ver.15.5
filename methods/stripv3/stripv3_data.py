"""Data preparation helpers for STRIPv3."""
import hashlib
import json
from pathlib import Path
import unicodedata

import torch


def read_json(path):
    path = Path(path)
    if path.suffix == '.jsonl':
        with path.open(encoding='utf-8') as stream:
            return [json.loads(line) for line in stream if line.strip()]
    rows = json.loads(path.read_text())
    if not isinstance(rows, list):
        raise ValueError('STRIPv3 JSON must contain a list; alternatively use JSONL')
    return rows


def canonical(text):
    return hashlib.sha256(' '.join(unicodedata.normalize('NFKC', text).split()).encode()).hexdigest()


def format_rows(rows, task):
    from data_processing.task_data import format_example
    result, seen = [], {}
    for row in rows:
        prompt, response = ((str(row['prompt']), str(row.get('response', '')))
                            if 'prompt' in row and isinstance(row['prompt'], str)
                            else format_example(row, task))
        identity = canonical(prompt)
        if identity in seen:
            if seen[identity] != response:
                raise ValueError('Conflicting responses for a duplicated prompt')
            continue
        seen[identity] = response
        result.append({'id': identity, 'prompt': prompt, 'response': response})
    return result


def get_rows(args, role):
    path = {'fit': args.train_file, 'eval': args.validation_file}[role]
    if path:
        rows = read_json(path)
    else:
        from datasets import load_dataset
        from data_processing.task_data import GENERATION, REASONING
        task = args.dataset_name
        if task not in GENERATION and task not in REASONING:
            raise ValueError('Unknown task; supply local prompt/response JSONL')
        if role == 'fit' and task in ('humaneval', 'mtbench'):
            raise ValueError('HumanEval/MTBench are evaluation tasks; supply a separate --train_file')
        dataset, subset = {**GENERATION, **REASONING}[task]
        split = 'train' if role == 'fit' else ('validation' if task in REASONING else 'test')
        if task == 'mtbench':
            split = 'train'  # Registry has only prompts; used exclusively for evaluation.
        rows = list(load_dataset(dataset, subset, split=split, cache_dir=args.cache_dir))
    rows = format_rows(rows, args.dataset_name)
    return rows


def check_disjoint(pools):
    names = list(pools)
    for i, name in enumerate(names):
        ids = {row['id'] for row in pools[name]}
        for other in names[i+1:]:
            if ids & {row['id'] for row in pools[other]}:
                raise ValueError(f'STRIPv3 data leakage: overlapping prompts in {name} and {other}')


def tokenize(rows, tokenizer, source_length, target_length, labeled=True):
    if source_length < 2 or target_length < 2:
        raise ValueError('STRIPv3 source and target lengths must each be >=2')
    result = []
    for row in rows:
        prompt = tokenizer.encode(row['prompt'], add_special_tokens=False)
        bos = [] if tokenizer.bos_token_id is None else [tokenizer.bos_token_id]
        prompt = bos + prompt[-(source_length-len(bos)):]
        if not prompt:
            raise ValueError('Empty prompt tokens')
        response = []
        if labeled:
            if not row['response'].strip():
                raise ValueError('STRIPv3 fitting/calibration requires nonempty response text')
            response = tokenizer.encode(row['response'], add_special_tokens=False)[:target_length-1]
            response += [tokenizer.eos_token_id]
        result.append({'id': row['id'], 'input_ids': torch.tensor(prompt+response, dtype=torch.long),
                       'labels': torch.tensor([-100]*len(prompt)+response, dtype=torch.long),
                       'prompt_length': len(prompt)})
    return result


def tokenizer_fingerprint(tokenizer):
    data = {'vocab': tokenizer.get_vocab(), 'special': tokenizer.special_tokens_map}
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()


