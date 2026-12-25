"""Dataset registry and editable task formatting. Local JSON/JSONL uses prompt/response."""
GLUE = {
    'cola': ('sentence',), 'sst2': ('sentence',), 'mrpc': ('sentence1', 'sentence2'),
    'qqp': ('question1', 'question2'), 'stsb': ('sentence1', 'sentence2'),
    'mnli': ('premise', 'hypothesis'), 'qnli': ('question', 'sentence'),
    'rte': ('sentence1', 'sentence2'), 'wnli': ('sentence1', 'sentence2'),
}
REASONING = {
    'boolq': ('google/boolq', None), 'piqa': ('ybisk/piqa', None),
    'siqa': ('allenai/social_i_qa', None), 'hellaswag': ('Rowan/hellaswag', None),
    'winogrande': ('allenai/winogrande', 'winogrande_xl'),
    'arcc': ('allenai/ai2_arc', 'ARC-Challenge'), 'arce': ('allenai/ai2_arc', 'ARC-Easy'),
    'obqa': ('allenai/openbookqa', 'main'),
}
GENERATION = {
    'mbpp': ('google-research-datasets/mbpp', 'sanitized'),
    'gsm8k': ('openai/gsm8k', 'main'), 'humaneval': ('openai/openai_humaneval', None),
    'math': ('EleutherAI/hendrycks_math', 'algebra'),
    'natural_question': ('google-research-datasets/natural_questions', 'default'),
    'e2e': ('tuetschek/e2e_nlg', None), 'cnn_dailymail': ('abisee/cnn_dailymail', '3.0.0'),
    'mtbench': ('HuggingFaceH4/mt_bench_prompts', None),
}

def load_task(args, family):
    from datasets import load_dataset
    if args.data_file:
        return load_dataset('json', data_files=args.data_file, split='train')
    registry = GLUE if family == 'glue' else REASONING if family == 'reasoning' else GENERATION
    path, config = ('nyu-mll/glue', args.task_name) if family == 'glue' else registry[args.task_name]
    return load_dataset(args.dataset_name or path, args.dataset_config or config, split=args.split)

def format_example(row, task):
    if 'prompt' in row and ('response' in row or task not in ('mbpp', 'humaneval', 'mtbench')):
        return row['prompt'], str(row.get('response', ''))
    if task == 'boolq':
        return f"{row['passage']}\nQuestion: {row['question']}\nAnswer:", 'yes' if row['answer'] else 'no'
    if task in ('arcc', 'arce', 'obqa'):
        choices = row['choices']
        prompt = row.get('question', row.get('question_stem', ''))
        return prompt + '\n' + '\n'.join(f'{k}: {v}' for k,v in zip(choices['label'], choices['text'])) + '\nAnswer:', str(row['answerKey'])
    if task in ('piqa', 'siqa', 'hellaswag', 'winogrande'):
        if task == 'piqa':
            prompt, choices, index = row['goal'], [row['sol1'], row['sol2']], int(row['label'])
        elif task == 'siqa':
            prompt, choices, index = row['context'] + '\n' + row['question'], [row['answerA'],row['answerB'],row['answerC']], int(row['label'])-1
        elif task == 'hellaswag':
            prompt, choices, index = row['ctx'], row['endings'], int(row['label'])
        else:
            prompt, choices, index = row['sentence'], [row['option1'],row['option2']], int(row['answer'])-1
        return prompt + '\n' + '\n'.join(f'{chr(65+i)}: {v}' for i,v in enumerate(choices)) + '\nAnswer:', chr(65+index)
    if task == 'mbpp': return row.get('prompt', row.get('text','')), row.get('code','')
    if task == 'gsm8k': return row['question'] + '\nAnswer:', row['answer']
    if task == 'humaneval': return row['prompt'], row.get('canonical_solution','')
    if task == 'math': return row['problem'] + '\nSolution:', row['solution']
    if task == 'e2e': return 'Describe: ' + row['meaning_representation'] + '\n', row['human_reference']
    if task == 'cnn_dailymail': return 'Summarize:\n' + row['article'] + '\nSummary:', row['highlights']
    if task == 'mtbench': return row['prompt'][0] if isinstance(row['prompt'], list) else row['prompt'], ''
    if task == 'natural_question':
        # NQ full schema: short answer offsets refer to document tokens.
        tokens = row['document']['tokens']['token']
        answers = []
        for annotation in row['annotations']['short_answers']:
            answers.extend(' '.join(tokens[s:e]) for s,e in zip(annotation['start_token'], annotation['end_token']))
        return row['question']['text'] + '\nAnswer:', answers[0] if answers else ''
    raise ValueError(f'No formatter for {task}')
