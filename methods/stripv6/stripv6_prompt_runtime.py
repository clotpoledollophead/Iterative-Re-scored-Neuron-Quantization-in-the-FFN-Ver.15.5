"""Train input soft prompts, then reuse the STRIPv6 backbone pruning algorithm."""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers.modeling_outputs import SequenceClassifierOutputWithPast

import methods.stripv6.stripv6_runtime as v6
from methods.stripv4.stripv4_runtime import TARGETS, evaluate, log_record
from core.strip_common import make_logger as make_structured_logger


def add_arguments(parser):
    group = parser.add_argument_group('STRIPv6 soft prompt tuning (no LoRA)')
    group.add_argument('--prompt_num_virtual_tokens', type=int, default=32,
                       help='Number of learned input embedding vectors, shared across task examples.')
    group.add_argument('--prompt_head_learning_rate', type=float, default=1e-4)
    group.add_argument('--prompt_max_grad_norm', type=float, default=1.0)
    group.add_argument('--prompt_gradient_checkpointing', action='store_true')


def prepare(args):
    if args.action != 'train' or args.version in {'statistics', 'gradient'} or args.time:
        raise ValueError('stripv6_prompt requires a complete train-mode experiment')
    if getattr(args, 'prompt_head_learning_rate', 1e-4) <= 0 or getattr(args, 'prompt_max_grad_norm', 1.0) <= 0:
        raise ValueError('Prompt head learning rate and gradient bound must be positive')
    if args.prompt_num_virtual_tokens < 1:
        raise ValueError('prompt_num_virtual_tokens must be positive')
    if set(args.target_modules or TARGETS) != set(TARGETS):
        raise ValueError('stripv6_prompt prunes all Q/K/V/O/Up/Down projections')
    if 'lora' in args.stripv6_bases:
        raise ValueError('LoRA-aligned bases require LoRA; use native or random for stripv6_prompt')
    if min(args.stripv6_guide_samples, args.stripv6_search_samples, args.stripv6_verify_samples,
           args.stripv6_block_size, args.stripv6_align_rank) < 1:
        raise ValueError('STRIPv6 sample counts and basis sizes must be positive')
    if args.max_eval_samples is not None:
        raise ValueError('stripv6_prompt requires the complete labeled evaluation split; omit max_eval_samples')
    args.target_modules = list(TARGETS)
    args.stripv6_bases = list(dict.fromkeys(['native', *args.stripv6_bases]))


class ProjectionSlot(nn.Module):
    """Replaceable backbone projection with no adapter or trainable extra parameters."""
    def __init__(self, layer):
        super().__init__()
        self.base_layer = layer

    def forward(self, inputs):
        return self.base_layer(inputs)


class SoftPromptModel(nn.Module):
    def __init__(self, model, tokens):
        super().__init__()
        model.requires_grad_(False)
        self.backbone = model
        self.config = model.config
        self.generation_config = getattr(model, 'generation_config', None)
        self.classification = hasattr(model, 'score')
        embedding = model.get_input_embeddings().weight
        # Vocabulary initialization preserves the pretrained embedding scale.
        ids = torch.randint(len(embedding), (tokens,), device=embedding.device)
        self.soft_prompt = nn.Parameter(embedding.detach()[ids].float().clone())
        if self.classification:
            model.score.float().requires_grad_(True)

    @property
    def device(self):
        return self.soft_prompt.device

    @property
    def dtype(self):
        return self.soft_prompt.dtype

    def guide_attention_mask(self, mask):
        return torch.cat((mask.new_ones((len(mask), len(self.soft_prompt))), mask), dim=1)

    def prepare_inputs(self, input_ids, attention_mask):
        embeds = self.backbone.get_input_embeddings()(input_ids)
        prompt = self.soft_prompt.to(embeds.dtype).unsqueeze(0).expand(len(input_ids), -1, -1)
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        mask = self.guide_attention_mask(attention_mask)
        return torch.cat((prompt, embeds), dim=1), mask

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        embeds, mask = self.prepare_inputs(input_ids, attention_mask)
        if self.training:
            kwargs.setdefault('use_cache', False)
        if self.classification:
            # inputs_embeds-only HF classifiers often pool at the final padded position.
            # Explicitly pool at the final visible ORIGINAL token, for either padding side.
            outputs = self.backbone.model(inputs_embeds=embeds, attention_mask=mask,
                                          return_dict=True, **kwargs)
            logits = self.backbone.score(outputs.last_hidden_state.to(self.backbone.score.weight.dtype))
            last = (torch.arange(mask.shape[1], device=mask.device)[None, :] * mask).max(-1).values
            pooled = logits[torch.arange(len(mask), device=mask.device), last]
            loss = F.cross_entropy(pooled.float(), labels) if labels is not None else None
            return SequenceClassifierOutputWithPast(loss=loss, logits=pooled,
                past_key_values=getattr(outputs, 'past_key_values', None),
                hidden_states=getattr(outputs, 'hidden_states', None),
                attentions=getattr(outputs, 'attentions', None))
        if labels is not None:
            labels = torch.cat((labels.new_full((len(labels), len(self.soft_prompt)), -100), labels), dim=1)
        return self.backbone(inputs_embeds=embeds, attention_mask=mask, labels=labels, **kwargs)

    @torch.no_grad()
    def generate(self, input_ids, attention_mask=None, **kwargs):
        embeds, mask = self.prepare_inputs(input_ids, attention_mask)
        # With ONLY inputs_embeds, HF returns generated tokens only. Restore the
        # original input IDs to preserve GenerationEvaluator's continuation slicing.
        continuation = self.backbone.generate(inputs_embeds=embeds, attention_mask=mask, **kwargs)
        return torch.cat((input_ids, continuation), dim=1)


def projection_modules(model):
    modules = {n: m for n, m in model.named_modules() if isinstance(m, ProjectionSlot)}
    expected = {n for n, _ in model.named_modules() if n.rsplit('.', 1)[-1] in TARGETS}
    if not modules or set(modules) != expected or any(hasattr(m, 'lora_A') for m in model.modules()):
        raise ValueError('stripv6_prompt requires plain backbone projections and zero LoRA adapters')
    if {n.rsplit('.', 1)[-1] for n in modules} != set(TARGETS):
        raise ValueError('Missing Q/K/V/O/Up/Down projections')
    return modules


def install(model, args):
    if any(hasattr(m, 'lora_A') for m in model.modules()):
        raise ValueError('Cannot install a soft prompt over a LoRA-adapted backbone')
    for name, module in list(model.named_modules()):
        if name.rsplit('.', 1)[-1] in TARGETS:
            parent, _, child = name.rpartition('.')
            setattr(model.get_submodule(parent), child, ProjectionSlot(module))
    model = SoftPromptModel(model, args.prompt_num_virtual_tokens)
    projection_modules(model)
    if getattr(args, 'prompt_gradient_checkpointing', False):
        model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    if args.adapter_path:
        state = torch.load(Path(args.adapter_path) / 'adapter.pt', map_location='cpu', weights_only=True)
        expected = {n: p for n, p in model.named_parameters() if p.requires_grad}
        if set(state) != set(expected) or any(state[n].shape != expected[n].shape for n in state):
            raise ValueError('Soft-prompt checkpoint names/shapes do not match')
        model.load_state_dict(state, strict=False)
    return model


def save_run_metadata(args):
    """Write run settings only. Never persist prompt, model, or optimizer tensors."""
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / 'run_config.json').write_text(json.dumps(vars(args), indent=2) + '\n')


def make_logger(args):
    return make_structured_logger(args, mode='stripv6_prompt')


def run(model, guide_loader, eval_loader, args, logger, **kwargs):
    log_record(logger, 'hyperparameters', adaptation='soft_prompt', lora_parameters=0,
               prompt_tokens=len(model.soft_prompt), prompt_parameters=model.soft_prompt.numel(),
               classifier_head_trained=model.classification, prompt_frozen_during_pruning=True)
    return v6.run(model, guide_loader, eval_loader, args, logger, **kwargs)


def ensure_trainable_fp32(model):
    """Keep optimizer parameters/moments FP32, casting only at the frozen backbone boundary."""
    model.soft_prompt.data = model.soft_prompt.data.float()
    if model.classification:
        model.backbone.score.float()


def optimizer_groups(model, args):
    groups = [dict(params=[model.soft_prompt], lr=args.learning_rate, weight_decay=0.0)]
    if model.classification:
        groups.append(dict(params=list(model.backbone.score.parameters()),
                           lr=args.prompt_head_learning_rate, weight_decay=0.0))
    return groups

