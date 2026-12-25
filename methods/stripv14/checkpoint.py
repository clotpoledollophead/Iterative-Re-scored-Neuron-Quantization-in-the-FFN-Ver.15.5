"""Explicit deployable checkpoint serialization; no model weights saved unless requested."""
import json
from pathlib import Path
import torch
from transformers import AutoConfig,AutoModelForCausalLM
from safetensors.torch import save_model,load_model,save_file,load_file
from .layers import ReducedAttention,ReducedMLP
from .mixed import MixedRowsLinear,NAMES,set_projection
from .hybrid import HybridMLP


def architecture(model):
    rows=[]
    for i,layer in enumerate(model.model.layers):
        rows.append(dict(layer=i,attention=layer.self_attn.spec() if isinstance(layer.self_attn,ReducedAttention) else None,
            mlp=layer.mlp.spec() if isinstance(layer.mlp,ReducedMLP) else None,
            hybrid_mlp=layer.mlp.spec() if isinstance(layer.mlp,HybridMLP) else None,
            mixed_linears={name:layer.get_submodule(name).spec() for name in NAMES if (not name.startswith('mlp.') or not isinstance(layer.mlp,HybridMLP)) and isinstance(layer.get_submodule(name),MixedRowsLinear)}))
    return dict(version='stripv14',layers=rows,dtype=str(next(model.parameters()).dtype).split('.')[-1])


def save_student(model,directory):
    path=Path(directory);path.mkdir(parents=True,exist_ok=True)
    model.config.save_pretrained(path)
    (path/'architecture.json').write_text(json.dumps(architecture(model),indent=2)+'\n')
    save_model(model,str(path/'student.safetensors'))
    rotary=model.model.rotary_emb
    buffers={'inv_freq':rotary.inv_freq.detach().cpu().clone()}
    original=getattr(rotary,'original_inv_freq',rotary.inv_freq)
    shared=original.data_ptr()==rotary.inv_freq.data_ptr() and original.dtype==rotary.inv_freq.dtype
    if not shared:buffers['original_inv_freq']=original.detach().cpu().clone()
    save_file(buffers,str(path/'rotary.safetensors'))
    state=dict(original_alias=shared,attention_scaling=float(rotary.attention_scaling),
        max_seq_len_cached=rotary.max_seq_len_cached,original_max_seq_len=rotary.original_max_seq_len)
    (path/'rotary_state.json').write_text(json.dumps(state,indent=2)+'\n')


def load_student(directory,device='cpu'):
    path=Path(directory);spec=json.loads((path/'architecture.json').read_text())
    config=AutoConfig.from_pretrained(path,local_files_only=True)
    dtype=getattr(torch,spec['dtype'])
    # Construct uninitialized modules to avoid allocating an original checkpoint.
    with torch.device('meta'):
        model=AutoModelForCausalLM.from_config(config,attn_implementation='sdpa',torch_dtype=dtype)
    for row in spec['layers']:
        layer=model.model.layers[row['layer']]
        if row['attention'] is not None:layer.self_attn=ReducedAttention.from_spec(row['attention'],device='meta',dtype=dtype)
        if row['mlp'] is not None:layer.mlp=ReducedMLP.from_spec(row['mlp'],device='meta',dtype=dtype)
        if row.get('hybrid_mlp') is not None:layer.mlp=HybridMLP.from_spec(row['hybrid_mlp'],device='meta',dtype=dtype)
        for name,linear_spec in row.get('mixed_linears',{}).items():
            set_projection(layer,name,MixedRowsLinear.from_spec(linear_spec,device='meta',dtype=dtype))
    model=model.to_empty(device=device)
    # RoPE buffers are nonpersistent in HF; rebuild their original-frequency state.
    rotary=model.model.rotary_emb
    model.model.rotary_emb=type(rotary)(config=model.config,device=device)
    rotary=model.model.rotary_emb
    buffers=load_file(str(path/'rotary.safetensors'),device=str(device))
    state=json.loads((path/'rotary_state.json').read_text())
    rotary.inv_freq=buffers['inv_freq']
    rotary.original_inv_freq=rotary.inv_freq if state['original_alias'] else buffers['original_inv_freq']
    rotary.attention_scaling=state['attention_scaling']
    rotary.max_seq_len_cached=state['max_seq_len_cached'];rotary.original_max_seq_len=state['original_max_seq_len']
    model.tie_weights()
    load_model(model,str(path/'student.safetensors'),strict=True,device=str(device))
    return model.eval().requires_grad_(False)
