from .lora_config import LoraConfig


def apply_adapter(model, mode, target_modules=None, **kwargs):
    mode = mode.lower()
    if mode == 'lora':
        from .lora_model import build_model
    elif mode == 'stripv3':
        from .stripv3_model import build_model
    elif mode in ('lora_moe', 'molora'):
        from .lora_moe_model import build_model
        if target_modules is None:
            from peft.utils.constants import TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING
            target_modules = TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING.get(model.config.model_type)
            if target_modules is None:
                raise ValueError('Specify target_modules for this LoRA-MoE model')
    else:
        raise ValueError(f'Unknown adapter: {mode}')
    return build_model(model, target_modules, **kwargs)
