"""Integration helpers for the directly copied FisherMoE training scripts."""
import json
from pathlib import Path
import torch


def add_arguments(parser):
    mode_action = parser._option_string_actions['--mode']
    mode_action.help = 'Adapter method: lora, molora (alias lora_moe), or stripv3'
    for flag in ('--train_file', '--validation_file', '--statistics_dir'):
        if flag not in parser._option_string_actions:
            parser.add_argument(flag)
    if '--dataset_name' in parser._option_string_actions:
        parser._option_string_actions['--task_name'] = parser._option_string_actions['--dataset_name']
    parser.add_argument('--max_train_samples', type=int)
    parser.add_argument('--max_eval_samples', type=int)
    parser.add_argument('--torch_dtype', choices=['float32', 'bfloat16', 'float16'], default=None)
    parser.add_argument('--action', choices=['train', 'predict'], default='train')
    parser.add_argument('--adapter_path')
    parser.add_argument('--strip_revision', default=None, help='HF commit SHA recommended')
    from methods.stripv11.stripv11_runtime import add_arguments as add_stripv11_arguments
    add_stripv11_arguments(parser)
    from methods.stripv6.stripv6_prompt_runtime import add_arguments as add_prompt_arguments
    add_prompt_arguments(parser)
    from methods.stripv3.stripv3_runtime import add_arguments as add_stripv3_arguments
    add_stripv3_arguments(parser)
    parser.add_argument('--max_new_tokens', type=int, default=64)
    parser.add_argument('--skip_plot', action='store_true')
    parser.add_argument('--load_model_on_gpu', action='store_true')
    parser.add_argument('--target_modules', nargs='+')
    # FisherMoE spellings remain canonical; accept previous project aliases.
    parser._option_string_actions['--r'] = parser._option_string_actions['--lora_rank']
    parser._option_string_actions['--rank'] = parser._option_string_actions['--lora_rank']
    parser._option_string_actions['--top_k'] = parser._option_string_actions['--topk']
    for name, value in [('lora_rank', 32), ('lora_alpha', 32), ('num_experts', 8),
                        ('topk', 2), ('mode', 'lora'), ('seed', 42), ('time', 0),
                        ('log_dir', 'logs'), ('output_dir', 'outputs/lora'),
                        ('statistics_dir', 'outputs/statistics')]:
        parser.set_defaults(**{name: value})


def prepare(args, *, allow_stripv4=False):
    requested_mode = args.mode.lower()
    joint_pruning = requested_mode in ("stripv4", "stripv5", "stripv6", "stripv6_layer", "stripv11", "stripv7", "stripv8", "stripv9", "stripv10", "stripv6_prompt")
    if joint_pruning and not allow_stripv4:
        raise ValueError(f'{requested_mode} is unsupported by this task runner')
    if args.adapter_path and args.mode.lower() != 'stripv3':
        saved = json.loads((Path(args.adapter_path)/'run_config.json').read_text())
        if requested_mode == 'stripv6_prompt':
            if saved.get('mode') != requested_mode:
                raise ValueError('stripv6_prompt requires a soft-prompt checkpoint')
            args.prompt_num_virtual_tokens = saved['prompt_num_virtual_tokens']
        for name in ('mode', 'model_name_or_path', 'lora_rank', 'lora_alpha', 'num_experts', 'topk', 'target_modules'):
            setattr(args, name, saved[name])
        if joint_pruning:
            if args.mode.lower() != ('stripv6_prompt' if requested_mode == 'stripv6_prompt' else 'lora'):
                raise ValueError(f'{requested_mode} requires an ordinary LoRA adapter checkpoint')
            args.mode = requested_mode
    args.mode = args.mode.lower()
    args.torch_dtype = args.torch_dtype or ('bfloat16' if args.mode in ('stripv3', 'stripv4', 'stripv5', 'stripv6', 'stripv6_layer', 'stripv11', 'stripv7', 'stripv8', 'stripv9', 'stripv10', 'stripv6_prompt') else 'float32')
    if args.mode not in ('lora', 'molora', 'lora_moe', 'stripv3', 'stripv4', 'stripv5', 'stripv6', 'stripv6_layer', 'stripv11', 'stripv7', 'stripv8', 'stripv9', 'stripv10', 'stripv6_prompt'):
        raise ValueError('Supported modes: lora, molora (alias lora_moe), stripv3, stripv4, stripv5, stripv6, stripv6_layer, stripv7, stripv8, stripv9, stripv10, stripv6_prompt')
    if args.mode == 'lora_moe':
        args.mode = 'molora'
    from core.result_paths import normalize
    normalize(args)
    for name in ('log_dir', 'output_dir', 'statistics_dir'):
        path = getattr(args, name, None)
        if path:
            Path(path).mkdir(parents=True, exist_ok=True)
    if args.load_model_on_gpu and not torch.cuda.is_available():
        raise ValueError('--load_model_on_gpu requires CUDA; omit it for CPU')
    if args.mode == 'molora' and not 1 <= args.topk <= args.num_experts:
        raise ValueError('Require 1 <= topk <= num_experts')
    if args.action == 'predict' and not args.adapter_path:
        raise ValueError('Prediction requires --adapter_path')
    if hasattr(args, 'learning_rate_router') and args.learning_rate_router is None:
        args.learning_rate_router = args.learning_rate
    return args


def install(model, args):
    if args.mode == 'stripv11':
        raise ValueError('STRIPv11 must use the frozen pure-prompt runner, with no adapter installation')
    if args.mode == 'stripv6_prompt':
        from methods.stripv6.stripv6_prompt_runtime import install
        return install(model, args)
    from models.lora_config import LoraConfig
    from models.peft import PeftAdapterMixin
    config = LoraConfig(peft_type='LORA' if args.mode in ('stripv4', 'stripv5', 'stripv6', 'stripv6_layer', 'stripv11', 'stripv7', 'stripv8', 'stripv9', 'stripv10') else args.mode.upper(), r=args.lora_rank,
        lora_alpha=args.lora_alpha, num_experts=args.num_experts, topk=args.topk,
        init_lora_weights='gaussian',
        target_modules=args.target_modules or ['q_proj', 'k_proj', 'v_proj', 'up_proj', 'down_proj'])
    # Explicitly use the copied local mixin, including for upstream AutoModel fallbacks.
    PeftAdapterMixin.add_adapter(model, config, adapter_name=config.peft_type)
    if hasattr(model, 'score'):
        model.score.requires_grad_(True)
    if args.adapter_path:
        state = torch.load(Path(args.adapter_path)/'adapter.pt', map_location='cpu', weights_only=True)
        expected = {n:p for n,p in model.named_parameters() if p.requires_grad}
        if set(state) != set(expected) or any(state[n].shape != expected[n].shape for n in state):
            raise ValueError('Adapter parameter names/shapes do not match the selected model')
        model.load_state_dict(state, strict=False)
        if args.action == 'predict':
            model.requires_grad_(False)
    return model


def save_run_config(accelerator, args):
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        (Path(args.output_dir) / 'run_config.json').write_text(
            json.dumps(vars(args), indent=2))



def local_data(args, train_split, eval_split):
    from datasets import load_dataset, DatasetDict
    if not args.train_file or not args.validation_file:
        raise ValueError('Supply separate --train_file and --validation_file')
    files = {train_split: args.train_file, eval_split: args.validation_file}
    kind = 'csv' if str(args.train_file).endswith('.csv') else 'json'
    data = load_dataset(kind, data_files=files)
    for split, limit in [(train_split,args.max_train_samples), (eval_split,args.max_eval_samples)]:
        if limit:
            data[split] = data[split].select(range(min(limit,len(data[split]))))
    return data


class Accuracy:
    def __init__(self):
        self.correct = self.count = 0
    def add_batch(self, predictions, references):
        predictions, references = torch.as_tensor(predictions), torch.as_tensor(references)
        self.correct += (predictions == references).sum().item()
        self.count += references.numel()
    def compute(self):
        result = {'accuracy': self.correct / max(1,self.count)}
        self.correct = self.count = 0
        return result


class GlueMetric:
    def __init__(self, task):
        self.task, self.predictions, self.references = task, [], []
    def add_batch(self, predictions, references):
        self.predictions.extend(torch.as_tensor(predictions).cpu().tolist())
        self.references.extend(torch.as_tensor(references).cpu().tolist())
    def compute(self):
        from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
        from scipy.stats import pearsonr, spearmanr
        p, y = self.predictions, self.references
        self.predictions, self.references = [], []
        if self.task == 'stsb':
            return {'pearson': float(pearsonr(y,p).statistic), 'spearmanr': float(spearmanr(y,p).statistic)}
        if self.task == 'cola':
            return {'matthews_correlation': float(matthews_corrcoef(y,p))}
        result = {'accuracy': float(accuracy_score(y,p))}
        if self.task in ('mrpc', 'qqp'):
            result['f1'] = float(f1_score(y,p,zero_division=0))
        return result


def predict_generation(model, tokenizer, loader, accelerator, args):
    model.to(accelerator.device).eval()
    predictions = []
    with torch.no_grad():
        for batch in loader:
            ids = batch['input_ids'].to(accelerator.device)
            mask = batch['attention_mask'].to(accelerator.device)
            output = model.generate(ids, attention_mask=mask, use_cache=True,
                max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
            predictions.extend(tokenizer.batch_decode(output[:,ids.shape[1]:], skip_special_tokens=True))
    if accelerator.is_main_process:
        (Path(args.output_dir)/'predictions.json').write_text(json.dumps(predictions,indent=2))
