"""Explicit classification labels for verbatim reasoning prompt/response files."""
import re


def choice_labels(prompt):
    return re.findall(r'^([A-E1-5]):', prompt, re.M)


def label_spec(datasets, task):
    names = ['no', 'yes'] if task == 'boolq' else sorted({str(x).strip() for x in datasets['train']['response']})
    mapping = {name: index for index, name in enumerate(names)}
    widths = []
    for dataset in datasets.values():
        for row in dataset:
            response = str(row['response']).strip()
            choices = choice_labels(row['prompt'])
            if task == 'boolq':
                if response not in mapping:
                    raise ValueError(f'Invalid BoolQ response: {response!r}')
            elif response not in choices or response not in mapping:
                raise ValueError(f'Response {response!r} does not match choices {choices!r}')
            widths.append(len(choices))
    return (max(widths) if task in ('arcc', 'arce') else len(names)), mapping


def encode_labels(examples, task, mapping):
    if task in ('arcc', 'arce'):
        return [choice_labels(prompt).index(str(response).strip())
                for prompt, response in zip(examples['prompt'], examples['response'])]
    return [mapping[str(response).strip()] for response in examples['response']]
