# coding=utf-8
# Copyright 2021 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
""" Finetuning a 🤗 Transformers model for sequence classification on GLUE."""
import argparse
import core.fisher_runtime as runtime
import logging
import math
import os
import re
import random
import numpy as np
import torch

import datasets
from datasets import load_dataset
import evaluate
from torch.utils.data.dataloader import DataLoader
from tqdm.auto import tqdm
from models import modeling_llama, modeling_mistral, modeling_qwen2
from core.tools import get_logger
import transformers
from accelerate import Accelerator
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    BitsAndBytesConfig,
    AutoTokenizer,
    DataCollatorWithPadding,
    PretrainedConfig,
    SchedulerType,
    default_data_collator,
    get_scheduler,
    set_seed,
)
from torch.optim import AdamW
from models import (
    # modeling_llama_original,
    # modeling_llama_sine,
    configuration_llama,
    configuration_mistral,
    configuration_qwen2
)
from data_processing.preprocess_functions import data_to_sequence_arc, data_to_sequence_classification, data_to_sequence_four_choices, data_to_sequence_three_choices, data_to_sequence_two_choices
# from transformers import LlamaForSequenceClassification as LFC_B
import peft
import json
from plot.plot import (
    draw_loss
)

import time
from multiprocessing import Pool
logger = logging.getLogger(__name__)

task_to_keys = {
    "mmlu": ("question", "choices"),
    "hellaswag": ("ctx", "endings"),
    "obqa": ("question_stem", "choices"),
    "arcc": ("prompt", "choices"),
    # "arcc": ("question", "choices"),
    "arce": ("prompt", "choices"),
    "piqa": ("goal", "sol1", "sol2"),
    "winogrande": ("sentence", "option1", "option2"),
    "siqa": ("question", "context"),
    "boolq": ("passage", "question")
    # "boolq": ("text", None)
}

task_to_info = {
    "mmlu": ("cais/mmlu", "all", "auxiliary_train", "test", "answer"),
    "hellaswag": ("AlekseyKorshuk/hellaswag", None, "train", "validation", "label"),
    "obqa": ("allenai/openbookqa", "main", "train", "test", "answerKey"),
    "arcc": ("mib-bench/arc_challenge", None, "train", "test", "label"),
    # "arcc": ("ibragim-bad/arc_challenge", None, "train", "test", "answerKey"),
    # "arce": ("ibragim-bad/arc_easy", None, "train", "test", "answerKey"),
    "arce": ("mib-bench/arc_easy", None, "train", "test", "label"),
    "piqa": ("Narpear/piqa", None, "train", "validation", "label"),
    "winogrande": ("jaypyon/Winogrande", None, "train", "validation", "answer"),
    "siqa": ("lighteval/siqa", None, "train", "validation", "label"),
    "boolq": ("google/boolq", None, "train", "validation", "answer")
    # "boolq": ("skrishna/boolq", None, "train", "test", "answer")
}

metrics = {
    "mmlu": "accuracy",
    "hellaswag": "accuracy",
    "obqa": "accuracy",
    "arcc": "accuracy",
    "arce": "accuracy",
    "piqa": "accuracy",
    "winogrande": "accuracy",
    "siqa": "accuracy",
    "boolq": "accuracy",
}

from models import lora_layer, lora_moe_layer, stripv3_layer

mode_mapping = {'lora': 'LORA', 'molora': 'MOLORA', 'stripv3': 'STRIPV3', 'stripv4': 'LORA', 'stripv5': 'LORA', 'stripv6': 'LORA', 'stripv6_layer': 'LORA', 'stripv7': 'LORA', 'stripv8': 'LORA', 'stripv9': 'LORA', 'stripv10': 'LORA', 'stripv6_prompt': 'SOFT_PROMPT'}
package_mapping = {'lora': lora_layer, 'molora': lora_moe_layer, 'stripv3': stripv3_layer}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Finetune a transformers model on a text classification task")
    parser.add_argument('--stripv6_layer_prompt_only', action='store_true',
                        help='Frozen LM answer scoring and layer-order pruning, with zero training steps.')
    parser.add_argument('--reasoning_input_format', choices=('native', 'prompt_response'), default='native',
                        help='Use native task fields, or preserve local prompt/response inputs verbatim.')
    parser.add_argument(
        "--version",
        type=str,
        default="",
        help="A special token to separate different versions of results.",
    )
    parser.add_argument(
        "--task_name",
        type=str,
        default=None,
        help="The name of the glue task to train on.",
        choices=list(task_to_keys.keys()),
    )
    parser.add_argument(
        "--baseline",
        type=str,
    )
    parser.add_argument(
        "--eval_steps", type=int, default=2000, help=""
    )
    parser.add_argument(
        "--mode", type=str, default="default"
    )
    parser.add_argument(
        "--train_file", type=str, default=None, help="A csv or a json file containing the training data."
    )
    parser.add_argument(
        "--validation_file", type=str, default=None, help="A csv or a json file containing the validation data."
    )
    parser.add_argument(
        "--log_dir", type=str, default=None, help="A dir to store log files."
    )
    parser.add_argument(
        "--output_dir", type=str, default=None, help="A dir to store log intermediate outputs."
    )
    parser.add_argument(
        "--scores_dir", type=str, default=None, help="A dir to store score files."
    )
    parser.add_argument(
        "--statistics_dir", type=str, default=None, help="A dir to store statistics files."
    )
    parser.add_argument(
        "--cache_dir", type=str, default=None, help="A dir to store models/datasets from huggingface."
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=128,
        help=(
            "The maximum total input sequence length after tokenization. Sequences longer than this will be truncated,"
            " sequences shorter will be padded if `--pad_to_max_lengh` is passed."
        ),
    )
    parser.add_argument(
        "--pad_to_max_length",
        action="store_true",
        help="If passed, pad all samples to `max_length`. Otherwise, dynamic padding is used.",
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
        required=True,
    )
    parser.add_argument(
        "--use_slow_tokenizer",
        action="store_true",
        help="If passed, will use a slow tokenizer (not backed by the 🤗 Tokenizers library).",
    )
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=8,
        help="Batch size (per device) for the training dataloader.",
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=8,
        help="Batch size (per device) for the evaluation dataloader.",
    )
    parser.add_argument(
        "--data_rank",
        type=int,
        default=16,
        help="Data rank.",
    )
    parser.add_argument(
        "--data_num",
        type=int,
        default=320,
        help="Data steps.",
    )
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=32,
        help="LoRA rank.",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=16,
        help="LoRA alpha.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-5,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--learning_rate_router",
        type=float,
        default=5e-8,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay to use.")
    parser.add_argument("--num_train_epochs", type=int, default=3, help="Total number of training epochs to perform.")
    parser.add_argument("--num_experts", type=int, default=8, help="Number of experts.")
    parser.add_argument("--topk", type=int, default=None, help="Top k experts.")
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform. If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--lr_scheduler_type",
        type=SchedulerType,
        default="linear",
        help="The scheduler type to use.",
        choices=["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"],
    )
    parser.add_argument(
        "--num_warmup_steps", type=int, default=0, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument("--experiment_group", type=int, default=None)
    parser.add_argument("--expert_scaling", type=float, default=1.0)
    # parser.add_argument("--output_dir", type=str, default=None, help="Where to store the final model.")
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument("--time", type=int)
    parser.add_argument('--max_source_length', type=int, default=None)
    parser.add_argument('--max_target_length', type=int, default=32)
    parser.add_argument('--tokenizer_name', default=None)
    parser.add_argument('--num_beams', type=int, default=1)
    runtime.add_arguments(parser)
    import methods.stripv4.stripv4_runtime as stripv4_runtime
    import methods.stripv5.stripv5_runtime as stripv5_runtime
    import methods.stripv6.stripv6_runtime as stripv6_runtime
    import methods.stripv7.stripv7_runtime as stripv7_runtime
    import methods.stripv8.stripv8_runtime as stripv8_runtime
    import methods.stripv9.stripv9_runtime as stripv9_runtime
    import methods.stripv10.stripv10_runtime as stripv10_runtime
    stripv4_runtime.add_arguments(parser)
    stripv5_runtime.add_arguments(parser)
    stripv6_runtime.add_arguments(parser)
    stripv7_runtime.add_arguments(parser)
    stripv8_runtime.add_arguments(parser)
    stripv9_runtime.add_arguments(parser)
    stripv10_runtime.add_arguments(parser)
    import methods.stripv12.stripv12_runtime as stripv12_runtime
    parser.add_argument('--stripv12_run', default=None)
    parser.add_argument('--stripv12_samples', type=int, default=16)
    parser.add_argument('--stripv12_lambda', type=float, default=1.0)
    normal_length = parser.get_default('max_length')
    parser.set_defaults(max_length=None)
    args = parser.parse_args(argv)
    if args.mode in stripv12_runtime.MODES:
        stripv12_runtime.prepare(args)
    else:
        if args.max_length is None:
            args.max_length = normal_length
        args = runtime.prepare(args, allow_stripv4=True)
    if args.mode == 'stripv11':
        import methods.stripv11.stripv11_runtime as stripv11_runtime
        stripv11_runtime.prepare(args)
    elif args.mode == 'stripv4':
        stripv4_runtime.prepare(args)
    elif args.mode == "stripv5":
        stripv5_runtime.prepare(args)
    elif args.mode == "stripv6_prompt":
        import methods.stripv6.stripv6_prompt_runtime as stripv6_prompt_runtime
        stripv6_prompt_runtime.prepare(args)
    elif args.mode == "stripv6_layer":
        import methods.stripv6.stripv6_layer_runtime as stripv6_layer_runtime
        stripv6_layer_runtime.prepare(args)
    elif args.mode == "stripv6":
        stripv6_runtime.prepare(args)
    elif args.mode == "stripv7":
        stripv7_runtime.prepare(args)
    elif args.mode == "stripv8":
        stripv8_runtime.prepare(args)
    elif args.mode == "stripv9":
        stripv9_runtime.prepare(args)
    elif args.mode == "stripv10":
        stripv10_runtime.prepare(args)

    # Sanity checks
    if args.task_name is None and args.train_file is None and args.validation_file is None:
        raise ValueError("Need either a task name or a training/validation file.")
    else:
        if args.train_file is not None:
            extension = args.train_file.split(".")[-1]
            assert extension in ["csv", "json", "jsonl"], "`train_file` should be a csv or a json file."
        if args.validation_file is not None:
            extension = args.validation_file.split(".")[-1]
            assert extension in ["csv", "json", "jsonl"], "`validation_file` should be a csv or a json file."

    # if args.output_dir is not None:
    #     os.makedirs(args.output_dir, exist_ok=True)

    return args
# VR_idx = 0
def find_all_indices(lst, target):
    # print(VR_idx)
    return [index for index, value in enumerate(lst) if value == target]

statistics = []
def get_aux_loss(model, adapter_name="default") -> torch.Tensor:
        model_loss = torch.tensor(0, dtype=torch.float).to(model.device)
        counter = 0
        max_losses = []
        avg_losses = []
        for name, module in model.named_modules():
            if hasattr(module, "layer_loss") and module.layer_loss != 0.0:
                # print(name)
                # counter += 1
                layer_loss = module.layer_loss * 1e-3
                max_losses.append(module.max_similarity)
                avg_losses.append(module.avg_similarity)
                model_loss += layer_loss
        # statistics["max aux loss:"].append(sum(max_losses)/len(max_losses))
        # statistics["avg aux loss:"].append(sum(avg_losses)/len(avg_losses))
        # print("max aux loss:", sum(max_losses)/len(max_losses))
        # print("avg aux loss:", sum(avg_losses)/len(avg_losses))
        return model_loss

def get_experts_count(model, adapter_name="default") -> torch.Tensor:
        count = {}
        for name, module in model.named_modules():
            if name.endswith('moe_layer'):
                count[name] = module[adapter_name].selected_experts_count
        return count

def main(argv=None, *, after_training=None):
    import sys
    requested = list(sys.argv[1:] if argv is None else argv)
    if '--mode=stripv14' in requested or any(
            item == '--mode' and i + 1 < len(requested) and requested[i + 1] == 'stripv14'
            for i, item in enumerate(requested)):
        from run_stripv14 import main as run_v14
        return run_v14(requested)
    args = parse_args(argv)
    set_seed(args.seed)
    import methods.stripv12.stripv12_runtime as stripv12_runtime
    if args.mode in stripv12_runtime.MODES:
        from methods.stripv6.stripv6_layer_prompt import run
        return run(args, pruning_runtime=stripv12_runtime, wrap_projections=False)
    if args.mode == 'stripv11':
        from methods.stripv6.stripv6_layer_prompt import run
        import methods.stripv11.stripv11_runtime as stripv11_runtime
        return run(args, pruning_runtime=stripv11_runtime, wrap_projections=False)
    if args.stripv6_layer_prompt_only:
        if args.mode != 'stripv6_layer':
            raise ValueError('stripv6_layer_prompt_only requires mode stripv6_layer')
        from methods.stripv6.stripv6_layer_prompt import run
        return run(args)
    if args.mode == "stripv3":
        from methods.stripv3.stripv3_runtime import main as strip_main
        args.dataset_name = args.task_name
        args.max_source_length = args.max_source_length or args.max_length
        return strip_main(args)
    save_file_name = f"{args.task_name}_{args.experiment_group if 'max' in args.mode else ''}_{args.expert_scaling if 'max' in args.mode else ''}_{args.model_name_or_path.split('/')[-1]}_{args.mode}_r{args.lora_rank}_alpha{args.lora_alpha}_experts{args.num_experts}_topk{args.topk}_seed{args.seed}_data{args.data_num}_{args.version}"
    pruning = args.mode in ('stripv6_prompt', 'stripv4', 'stripv5', 'stripv6', 'stripv6_layer', 'stripv7', 'stripv8', 'stripv9', 'stripv10')
    post_fit_processing = pruning and args.mode != 'stripv9'
    if pruning:
        if args.mode == 'stripv10':
            import methods.stripv10.stripv10_runtime as pruning_runtime
        elif args.mode == 'stripv9':
            import methods.stripv9.stripv9_runtime as pruning_runtime
        elif args.mode == 'stripv8':
            import methods.stripv8.stripv8_runtime as pruning_runtime
        elif args.mode == 'stripv7':
            import methods.stripv7.stripv7_runtime as pruning_runtime
        elif args.mode == 'stripv6_prompt':
            import methods.stripv6.stripv6_prompt_runtime as pruning_runtime
        elif args.mode == 'stripv6_layer':
            import methods.stripv6.stripv6_layer_runtime as pruning_runtime
        elif args.mode == 'stripv6':
            import methods.stripv6.stripv6_runtime as pruning_runtime
        elif args.mode == 'stripv5':
            import methods.stripv5.stripv5_runtime as pruning_runtime
        else:
            import methods.stripv4.stripv4_runtime as pruning_runtime
        logger = pruning_runtime.make_logger(args)
        pruning_runtime.log_record(logger, 'hyperparameters', **vars(args))
    else:
        logger = get_logger(save_file_name, args.log_dir)
    # Initialize the accelerator. We will let the accelerator handle device placement for us in this example.
    accelerator = Accelerator()
    
    if pruning and accelerator.num_processes != 1:
        raise ValueError('Backbone pruning supports one process')
    if not pruning:
        logger.info(accelerator.state)
    # nlp_parser = NLPParser(device="cuda")

    logger.setLevel(logging.INFO if accelerator.is_local_main_process else logging.ERROR)
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()
    # print(task_to_info[args.task_name])
    # exit()
    raw_datasets = (runtime.local_data(args, task_to_info[args.task_name][2], task_to_info[args.task_name][3])
                    if args.train_file else load_dataset(task_to_info[args.task_name][0], task_to_info[args.task_name][1], cache_dir=args.cache_dir))
    
    
    if args.reasoning_input_format == 'prompt_response':
        from data_processing.reasoning_prompt_data import label_spec
        if not args.train_file:
            raise ValueError('prompt_response requires explicit local train/evaluation files')
        num_labels, label_to_id = label_spec(raw_datasets, args.task_name)
    elif args.task_name in ["arcc", "arce"]:
        num_labels = 0
        for split in ["train", "test"]:
            for i in range(len(raw_datasets[split])):
                choices = raw_datasets[split][i][task_to_keys[args.task_name][1]]["label"]
                if len(choices) > num_labels:
                    num_labels = len(choices)
    elif args.task_name in ["hellaswag", "obqa"]:
        num_labels = 4
        label_list = ["A", "B", "C", "D"]
        label_to_id = {l: i for i, l in enumerate(label_list)}
    elif args.task_name in ["siqa"]:
        label_list = sorted(set(raw_datasets[task_to_info[args.task_name][2]][task_to_info[args.task_name][4]]))
        label_to_id = {l: i for i, l in enumerate(label_list)}
        num_labels = len(label_list)
    elif args.task_name in ["piqa", "winogrande"]:
        if args.task_name == "winogrande":
            raw_datasets.pop("test", None)
        label_list = sorted(set(raw_datasets[task_to_info[args.task_name][2]][task_to_info[args.task_name][4]]))
        label_to_id = {l: i for i, l in enumerate(label_list)}
        num_labels = len(label_list)
    elif args.task_name in ["boolq"]:
        label_to_id = {False: 0, True: 1}
        num_labels = 2

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=not args.use_slow_tokenizer, cache_dir=args.cache_dir)

    if tokenizer.pad_token == None:
        # tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        # model.resize_token_embeddings(len(tokenizer))
        tokenizer.pad_token_id = tokenizer.eos_token_id
        tokenizer.pad_token = tokenizer.eos_token
    # Preprocessing the datasets
    
    if len(task_to_keys[args.task_name]) == 2:
        sentence1_key, sentence2_key = task_to_keys[args.task_name]
    elif len(task_to_keys[args.task_name]) == 3:
        sentence1_key, choice1_key, choice2_key = task_to_keys[args.task_name]
    

    def preprocess_function(examples):
        if args.reasoning_input_format == 'prompt_response':
            from data_processing.reasoning_prompt_data import encode_labels
            result = tokenizer(examples['prompt'], max_length=args.max_length, padding=True, truncation=True)
            result['labels'] = encode_labels(examples, args.task_name, label_to_id)
            return result
        # sentence1 = examples[sentence1_key]
        # sentence2 = examples[sentence2_key]
        # print(args.task_name)
        if args.task_name in ["arcc", "arce"]:
            label_key = task_to_info[args.task_name][4]
            if sentence1_key == 'prompt':
                sentences = (examples[sentence1_key],)
                labels = [choices['label'].index(label) for choices, label in
                          zip(examples[sentence2_key], examples[label_key])]
            else:
                sentences, labels = data_to_sequence_arc(examples, sentence1_key, sentence2_key,
                                                         label_key=label_key, args=args)
        elif args.task_name in ["hellaswag", "obqa"]:
            sentences = data_to_sequence_four_choices(examples, sentence1_key, sentence2_key, args)
        elif args.task_name in ["siqa"]:
            sentences = data_to_sequence_three_choices(examples, sentence1_key, sentence2_key, args)
        elif args.task_name in ["piqa", "winogrande"]:
            sentences = data_to_sequence_two_choices(examples, sentence1_key, choice1_key=task_to_keys[args.task_name][1], choice2_key=task_to_keys[args.task_name][2], args=args)
        elif args.task_name in ["boolq"]:
            sentences = data_to_sequence_classification(examples, sentence1_key, sentence2_key, args)
        result = tokenizer(*sentences, max_length=args.max_length, padding=True, truncation=True)

        #     result = tokenizer(*sentences, max_length=args.max_length, padding=True, truncation=True)
        # else:
        #     result = tokenizer(*sentences, padding=False, truncation=True)
        if args.task_name in ["arcc", "arce"]:
            result["labels"] = labels
        elif args.task_name not in ["arcc", "arce"]:
            # print(len(examples[task_to_info[args.task_name][4]]))
            if examples[task_to_info[args.task_name][4]][0] not in label_to_id:
                # print(len(examples[task_to_info[args.task_name][4]]))
                # exit()
                result["labels"] = [int(each) for each in examples[task_to_info[args.task_name][4]]]
            else:
                result["labels"] = [label_to_id[l] for l in examples[task_to_info[args.task_name][4]]]

        return result
    
    processed_datasets = raw_datasets.map(
        preprocess_function, batched=True, remove_columns=raw_datasets[task_to_info[args.task_name][3]].column_names
    )
    
    start = time.time()
    config = AutoConfig.from_pretrained(args.model_name_or_path, num_labels=num_labels, cache_dir=args.cache_dir)
    factories = {'llama': modeling_llama.LlamaForSequenceClassification,
                 'qwen2': modeling_qwen2.Qwen2ForSequenceClassification,
                 'mistral': modeling_mistral.MistralForSequenceClassification}
    factory = factories.get(config.model_type, AutoModelForSequenceClassification)
    model = factory.from_pretrained(args.model_name_or_path, config=config,
        cache_dir=args.cache_dir, torch_dtype=getattr(torch, args.torch_dtype))
    model = model.to(accelerator.device)
    lora_rank = args.lora_rank
    lora_alpha = args.lora_alpha
    model = runtime.install(model, args)

    if args.target_modules and args.mode != 'stripv6_prompt':
        actual = {name for name, module in model.named_modules() if hasattr(module, 'lora_A') and len(module.lora_A)}
        expected = {name for name, module in model.named_modules() if name.rsplit('.', 1)[-1] in args.target_modules}
        if actual != expected:
            raise ValueError(f'LoRA scope mismatch: {actual ^ expected}')
    if not pruning:
        logger.info('Hyperparameters: %s', json.dumps(vars(args), default=str))

    time_used = time.time() - start
    num_param = 0

    for name, param in model.named_parameters():
        if param.requires_grad:
            sub_num_param = 1
            for dim in param.shape:
                sub_num_param *= dim  
            num_param += sub_num_param
    if not pruning:
        logger.info("Number of Trainable Parameters: %d"%(int(num_param))) 
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(dtype=getattr(torch, args.torch_dtype))
    if args.mode == 'stripv6_prompt':
        pruning_runtime.ensure_trainable_fp32(model)

    train_dataset = processed_datasets[task_to_info[args.task_name][2]]
    eval_dataset_name = task_to_info[args.task_name][3]
    eval_dataset = processed_datasets[eval_dataset_name]

    if args.action == 'predict':
        loader = DataLoader(eval_dataset, batch_size=args.per_device_eval_batch_size,
                            collate_fn=DataCollatorWithPadding(tokenizer))
        predictions = []
        model.eval()
        with torch.no_grad():
            for batch in loader:
                batch = {k:v.to(accelerator.device) for k,v in batch.items()}
                predictions.extend(model(**batch).logits.argmax(-1).cpu().tolist())
        if accelerator.is_main_process:
            with open(os.path.join(args.output_dir, 'predictions.json'), 'w') as f:
                json.dump(predictions, f)
        return

    # Log a few random samples from the training set:
    # for index in random.sample(range(len(train_dataset)), 3):
    #     logger.info(f"Sample {index} of the training set: {train_dataset[index]}.")

    # DataLoaders creation:
    if args.pad_to_max_length:
        data_collator = default_data_collator
    else:
        data_collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=None)

    if post_fit_processing:
        verify_pruning = args.mode in ('stripv5', 'stripv6', 'stripv6_layer', 'stripv6_prompt')
        guide_size = getattr(args, f'{"stripv6" if args.mode in ("stripv6_prompt", "stripv6_layer") else args.mode}_guide_samples')
        search_size = getattr(args, f'{"stripv6" if args.mode in ("stripv6_prompt", "stripv6_layer") else args.mode}_search_samples')
        verify_size = getattr(args, f'{"stripv6" if args.mode in ("stripv6_prompt", "stripv6_layer") else args.mode}_verify_samples') if verify_pruning else 0
        held_size = guide_size + search_size + verify_size
        if len(train_dataset) <= held_size:
            raise ValueError(f'{args.mode} needs more training examples than its held-out split sizes')
        if verify_pruning:
            train_dataset = train_dataset.add_column('split_label', train_dataset['labels'])
            train_dataset = train_dataset.class_encode_column('split_label')

        def split_pruning_data(dataset, test_size, seed, role):
            if verify_pruning:
                from collections import Counter

                counts = Counter(dataset['split_label'])
                if min(counts.values()) >= 2 and min(test_size, len(dataset) - test_size) >= len(counts):
                    return dataset.train_test_split(test_size=test_size, seed=seed,
                                                    stratify_by_column='split_label')
                pruning_runtime.log_record(logger, 'hyperparameters', split=role,
                                           split_strategy='seeded_random', label_counts=dict(counts))
            return dataset.train_test_split(test_size=test_size, seed=seed)

        split = split_pruning_data(train_dataset, held_size, args.seed, 'fit_holdout')
        train_dataset, held = split['train'], split['test']
        if verify_pruning:
            train_dataset = train_dataset.remove_columns('split_label')
            split = split_pruning_data(held, verify_size, args.seed + 1, 'verification')
            verify = split['test'].remove_columns('split_label')
            held = split_pruning_data(split['train'], guide_size, args.seed + 2, 'guide')
            guide = held['test'].remove_columns('split_label')
            search = held['train'].remove_columns('split_label')
        else:
            guide, search = held.select(range(guide_size)), held.select(range(guide_size, held_size))
        guide_loader = DataLoader(guide, collate_fn=data_collator,
                                  batch_size=1 if args.mode in ('stripv5', 'stripv7') else args.per_device_eval_batch_size)
        search_loader = DataLoader(search, collate_fn=data_collator, batch_size=args.per_device_eval_batch_size)
        pruning_inputs = {'search_loader': search_loader}
        if verify_pruning:
            pruning_inputs['verify_loader'] = DataLoader(
                verify, collate_fn=data_collator, batch_size=args.per_device_eval_batch_size)
        if args.adapter_path:
            eval_loader = DataLoader(eval_dataset, collate_fn=data_collator,
                                     batch_size=args.per_device_eval_batch_size)
            return pruning_runtime.run(model, guide_loader, eval_loader, args, logger, **pruning_inputs)

    train_dataloader = DataLoader(
        train_dataset, shuffle=True, collate_fn=data_collator, batch_size=args.per_device_train_batch_size
    )
    eval_dataloader = DataLoader(eval_dataset, collate_fn=data_collator, batch_size=args.per_device_eval_batch_size)
    
    # Optimizer
    # Split weights in two groups, one with weight decay and the other not.
    no_decay = ["bias", "LayerNorm.weight"]
    if args.mode == "lora" or pruning:
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
                "weight_decay": args.weight_decay,
                "lr": args.learning_rate
            },
            {
                "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
                "lr": args.learning_rate
            },
        ]
    else:
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay) and "rout" not in n],
                "weight_decay": args.weight_decay,
                "lr": args.learning_rate
            },
            {
                "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay) and "rout" in n],
                "weight_decay": args.weight_decay,
                "lr": args.learning_rate_router
            },
            {
                "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
                "lr": args.learning_rate
            },
        ]

    if args.mode == 'stripv6_prompt':
        optimizer_grouped_parameters = pruning_runtime.optimizer_groups(model, args)
    optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate)

    model = model.to(accelerator.device)
    
    # Prepare everything with our `accelerator`.
    model, optimizer, train_dataloader, eval_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader
    )
    


    # Scheduler and math around the number of training steps.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    else:
        args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    if args.mode == 'stripv8':
        pruning_runtime.log_planned_compression(accelerator.unwrap_model(model), args, logger)

    two_stage = None
    if args.mode == 'stripv7':
        two_stage = pruning_runtime.TwoStagePruning(
            accelerator.unwrap_model(model), guide_loader, search_loader, eval_dataloader, args, logger)

    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=args.num_warmup_steps,
        num_training_steps=args.max_train_steps,
    )

    # Get the metric function
    if args.task_name is not None:
        metric = runtime.Accuracy()

    if args.mode in ('stripv6_prompt', 'stripv5', 'stripv6', 'stripv6_layer', 'stripv7', 'stripv8', 'stripv9', 'stripv10'):
        pruning_runtime.log_record(logger, 'hyperparameters', fit_samples=len(train_dataset),
                                   epochs=args.num_train_epochs, optimization_steps=args.max_train_steps)
    else:
        logger.info(f"Initialization time: {time_used} seconds.")
        # Train!
        total_batch_size = args.per_device_train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
        logger.info(f"Run {args.time} hours.")
        logger.info("***** Running training *****")
        logger.info(f"  Num examples = {len(train_dataset)}")
        logger.info(f"  Num Epochs = {args.num_train_epochs}")
        logger.info(f"  Instantaneous batch size per device = {args.per_device_train_batch_size}")
        logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
        logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
        logger.info(f"  Total optimization steps = {args.max_train_steps}")
    # Only show the progress bar once on each machine.
    progress_bar = tqdm(range(args.max_train_steps), disable=not accelerator.is_local_main_process)
    # exit()
    completed_steps = 0
    max_score = 0.
    loss_curve = []
    val = True
    start_time = time.time()
    if args.version == "gradient":
        gradient_curve = {}
    for epoch in range(args.num_train_epochs):
        model.train()
        progress_bar.set_description(f"Training epoch[{epoch+1}/{args.num_train_epochs}]")
        for step, batch in enumerate(train_dataloader):
            
            outputs = model(**batch)
            
            loss = outputs.loss + get_aux_loss(model, adapter_name=mode_mapping[args.mode])
            window_start = (step // args.gradient_accumulation_steps) * args.gradient_accumulation_steps
            loss = loss / min(args.gradient_accumulation_steps, len(train_dataloader) - window_start)
            loss_curve.append(loss.item())
            
            accelerator.backward(loss)

            if args.version == "gradient":
                for name, param in model.named_parameters():
                    if param.requires_grad and param.grad is not None:
                        if name not in gradient_curve:
                            gradient_curve[name] = []
                        gradient_curve[name].append(torch.mean(torch.abs(param.grad.detach())).float().cpu().item())

            if (step + 1) % args.gradient_accumulation_steps == 0 or step == len(train_dataloader) - 1:
                if args.mode == 'stripv6_prompt':
                    norm = accelerator.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), args.prompt_max_grad_norm)
                    if not torch.isfinite(norm):
                        raise ValueError('Non-finite soft-prompt gradient norm')
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                progress_bar.update(1)
                progress_bar.set_postfix(
                    loss=loss.item()
                )
                completed_steps += 1
                if two_stage is not None and completed_steps == pruning_runtime.WARMUP_STEPS:
                    two_stage.early()
                val = True
            else:
                val = False

            should_evaluate = val and (completed_steps % args.eval_steps == 0 or completed_steps >= args.max_train_steps)
            if pruning and should_evaluate:
                model.eval()
                fit_scores, _ = pruning_runtime.evaluate(model, eval_dataloader, accelerator.device)
                pruning_runtime.log_record(logger, 'evaluation', phase='fit',
                                           step=completed_steps, epoch=epoch + 1, **fit_scores)
                model.train()

            if not pruning and should_evaluate:
                if args.version == "statistics":
                    for name, module in model.named_modules():
                        if hasattr(module, "logits") and isinstance(module.logits, list):
                            module.logits = [0 for _ in range(module.num_experts)]
                elif args.version == "gradient":
                    with open(os.path.join(args.statistics_dir, f"{save_file_name}_gradient.json"), "w", encoding="utf-8") as f:
                        json.dump(gradient_curve, f, ensure_ascii=False, indent=2)
                    with open(os.path.join(args.statistics_dir, f"{save_file_name}_loss.json"), "w", encoding="utf-8") as f:
                        json.dump({"loss": loss_curve}, f, ensure_ascii=False, indent=2)
                    exit()
                model.eval()
                eval_results = []
                # for name, module in model.named_modules():
                #     if name.endswith('moe_layer'):
                #         module[mode_mapping[args.mode]].selected_experts_count = [0 for _ in range(module.num_experts)]
                with torch.no_grad():
                    for step, batch in tqdm(enumerate(eval_dataloader), total=len(eval_dataloader), desc="Evaluating"):

                        outputs = model(**batch)
                        # print(outputs.hidden_states[0])
                        predictions = outputs.logits.argmax(dim=-1)
                        metric.add_batch(
                            predictions=accelerator.gather(predictions),
                            references=accelerator.gather(batch["labels"]),
                        )
                        # for name, module in model.named_modules():
                        #     if name.endswith('moe_layer'):
                        #         print(module[mode_mapping[args.mode]].selected_experts_count)
                        preds = accelerator.gather(predictions).cpu().numpy().tolist()
                        labels = accelerator.gather(batch["labels"]).cpu().numpy().tolist()
                        if "input_ids" in batch:
                            input_ids = accelerator.gather(batch["input_ids"]).cpu().numpy().tolist()
                        else:
                            input_ids = ["N/A"] * len(preds)

                        for inp, lbl, pred in zip(input_ids, labels, preds):
                            eval_results.append({
                                "input": tokenizer.decode(inp),          # 若想轉回文字，可在此decode
                                "label": lbl,
                                "prediction": pred
                            })

                        if args.version == "statistics":
                            st = {}
                            for name, module in model.named_modules():
                                if hasattr(module, "logits") and isinstance(module.logits, list):
                                    st[name] = module.logits

                            with open(os.path.join(args.statistics_dir, f"{save_file_name}_statistics.json"), "w", encoding="utf-8") as f:
                                json.dump(st, f, ensure_ascii=False, indent=2)
                    if args.version == "statistics":
                        exit()

                    if not args.skip_plot:
                        draw_loss(f"{args.task_name}{args.version}_lr{args.learning_rate}_batch{args.per_device_train_batch_size}", loss_curve, args.output_dir)
                    eval_metric = metric.compute()
                    
                    logger.info(f"epoch {epoch}: {eval_metric}")
                    if eval_metric[metrics[args.task_name]] > max_score:
                        max_score = eval_metric[metrics[args.task_name]]

                        save_path = os.path.join(args.output_dir, f"{save_file_name}.json")
                        with open(save_path, "w", encoding="utf-8") as f:
                            json.dump(eval_results, f, ensure_ascii=False, indent=2)

                        with open(os.path.join(args.output_dir, f"{save_file_name}_expert_count.json"), "w", encoding="utf-8") as f:
                            json.dump(get_experts_count(model, adapter_name=mode_mapping[args.mode]), f, ensure_ascii=False, indent=2)
                model.train()
                if args.time > 0 and (time.time() - start_time) / 3600 >= args.time:
                    exit()
            if completed_steps >= args.max_train_steps:
                break
        if completed_steps >= args.max_train_steps:
            break
    if not pruning:
        logger.info(f"Max {metrics[args.task_name]}: {max_score}")


    if args.mode == 'stripv6_prompt':
        pruning_runtime.save_run_metadata(args)
    if after_training is not None:
        runtime.save_run_config(accelerator, args)
        after_training(accelerator.unwrap_model(model), args)
    if two_stage is not None:
        two_stage.finish()
    elif post_fit_processing:
        if args.mode in ('stripv8', 'stripv9', 'stripv10'):
            pruning_inputs['fit_loader'] = train_dataloader
        pruning_runtime.run(accelerator.unwrap_model(model), guide_loader, eval_dataloader, args, logger,
                            **pruning_inputs)

if __name__ == "__main__":
    main()
