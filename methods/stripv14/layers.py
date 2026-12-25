"""Executable reduced attention with original-frequency RoPE and dense smaller MLPs."""
import warnings
import torch
from torch import nn
from torch.nn import functional as F
from transformers.activations import ACT2FN


def frozen_linear(weight, bias=None):
    layer=nn.Linear(weight.shape[1],weight.shape[0],bias=bias is not None,device=weight.device,dtype=weight.dtype)
    layer.weight=nn.Parameter(weight.detach().contiguous(),requires_grad=False)
    if bias is not None:layer.bias=nn.Parameter(bias.detach().clone(),requires_grad=False)
    return layer


class HeadNorm(nn.Module):
    def __init__(self,weight,eps):
        super().__init__();self.weight=nn.Parameter(weight.detach().clone(),requires_grad=False);self.eps=eps
    def forward(self,x):
        dtype=x.dtype;y=x.float();y=y*torch.rsqrt(y.square().mean(-1,keepdim=True)+self.eps)
        return self.weight*y.to(dtype)


class ReducedAttention(nn.Module):
    """Separate score/value widths. DynamicCache supported; StaticCache explicitly rejected."""
    def __init__(self,q,k,v,o,*,heads,kv_heads,original_head_dim,rope_indices,layer_idx,
                 scaling,q_norm=None,k_norm=None,sliding_window=None):
        super().__init__()
        self.q_proj,self.k_proj,self.v_proj,self.o_proj=q,k,v,o
        self.num_heads,self.num_key_value_heads=heads,kv_heads
        self.num_key_value_groups=heads//kv_heads
        self.head_dim=q.out_features//heads;self.value_dim=v.out_features//kv_heads
        if heads%kv_heads or self.head_dim!=k.out_features//kv_heads:raise ValueError('Invalid Q/KV mapping')
        if self.head_dim%2 or o.in_features!=heads*self.value_dim:raise ValueError('Invalid reduced head dimensions')
        if len(rope_indices)!=self.head_dim:raise ValueError('RoPE map size mismatch')
        self.original_head_dim=original_head_dim;self.layer_idx=layer_idx;self.scaling=scaling
        self.q_norm=q_norm if q_norm is not None else nn.Identity()
        self.k_norm=k_norm if k_norm is not None else nn.Identity()
        self.sliding_window=sliding_window;self.is_causal=True;self.attention_dropout=0.
        self.require_fused=False;self.backend_counts={}
        self.register_buffer('rope_indices',torch.as_tensor(rope_indices,dtype=torch.long,device=q.weight.device))

    def forward(self,hidden_states,position_embeddings=None,attention_mask=None,past_key_values=None,
                cache_position=None,**kwargs):
        if position_embeddings is None:raise ValueError('V14 requires original-dimension position_embeddings')
        if past_key_values is None:past_key_values=kwargs.get('past_key_value')
        b,t,_=hidden_states.shape
        q=self.q_norm(self.q_proj(hidden_states).view(b,t,self.num_heads,self.head_dim)).transpose(1,2)
        k=self.k_norm(self.k_proj(hidden_states).view(b,t,self.num_key_value_heads,self.head_dim)).transpose(1,2)
        v=self.v_proj(hidden_states).view(b,t,self.num_key_value_heads,self.value_dim).transpose(1,2)
        cos,sin=position_embeddings
        cos=cos.index_select(-1,self.rope_indices).unsqueeze(1)
        sin=sin.index_select(-1,self.rope_indices).unsqueeze(1)
        def rotate(x):
            first,second=x.chunk(2,dim=-1);return torch.cat((-second,first),dim=-1)
        q=q*cos+rotate(q)*sin;k=k*cos+rotate(k)*sin
        if past_key_values is not None:
            if 'static' in type(past_key_values).__name__.lower():
                raise ValueError('StaticCache must be allocated with V14 per-layer widths; use DynamicCache')
            if getattr(past_key_values,'is_compileable',False):raise ValueError('V14 supports dynamic caches only')
            k,v=past_key_values.update(k,v,self.layer_idx,dict(cos=cos,sin=sin,cache_position=cache_position))
        mask=attention_mask
        if mask is not None:mask=mask[..., :k.shape[-2]]
        if mask is None and t>1 and k.shape[-2]!=t:
            keypos=torch.arange(k.shape[-2],device=q.device)
            querypos=torch.arange(k.shape[-2]-t,k.shape[-2],device=q.device)
            mask=keypos[None,:]<=querypos[:,None]
        # Handle a local causal window even when the host supplied no explicit mask.
        if self.sliding_window is not None:
            querypos=(cache_position.to(q.device) if cache_position is not None else
                      torch.arange(k.shape[-2]-t,k.shape[-2],device=q.device))
            keypos=torch.arange(k.shape[-2],device=q.device)+querypos[-1]-k.shape[-2]+1
            allowed=(keypos[None,:]<=querypos[:,None])&(keypos[None,:]>querypos[:,None]-self.sliding_window)
            if mask is None:mask=allowed
            elif mask.dtype==torch.bool:mask=mask&allowed
            else:mask=mask.masked_fill(~allowed,torch.finfo(q.dtype).min)
        causal=mask is None and t>1;gqa=self.num_key_value_groups!=1
        if q.is_cuda:
            if mask is not None:
                if mask.dtype==torch.bool:
                    mask=torch.zeros_like(mask,dtype=q.dtype).masked_fill(~mask,torch.finfo(q.dtype).min)
                else:mask=mask.to(q.dtype)
                while mask.ndim<4:mask=mask.unsqueeze(0)
                mask=mask.expand(b,mask.shape[1],mask.shape[-2],mask.shape[-1])
                # Efficient SDPA needs aligned bias row strides, not a padded KV sequence.
                padding=(-mask.shape[-1])%8
                if padding:mask=F.pad(mask,(0,padding))[...,:k.shape[-2]]
            from torch.nn.attention import sdpa_kernel,SDPBackend
            params=torch.backends.cuda.SDPAParams(q,k,v,mask,0.,causal,gqa)
            if torch.backends.cuda.can_use_flash_attention(params):
                backend=SDPBackend.FLASH_ATTENTION;name='flash'
            else:
                # Efficient attention accepts explicit masks but needs equal head counts.
                if gqa:k=k.repeat_interleave(self.num_key_value_groups,1);v=v.repeat_interleave(self.num_key_value_groups,1);gqa=False
                params=torch.backends.cuda.SDPAParams(q,k,v,mask,0.,causal,False)
                if torch.backends.cuda.can_use_efficient_attention(params):backend=SDPBackend.EFFICIENT_ATTENTION;name='efficient'
                else:
                    if self.require_fused:raise RuntimeError('No fused SDPA backend for V14 shape/mask; change dimensions or allow reference attention')
                    backend=SDPBackend.MATH;name='math'
                    if 'math' not in self.backend_counts:warnings.warn('V14 SDPA math fallback is explicitly recorded; do not claim fused-kernel speedups',stacklevel=2)
            self.backend_counts[name]=self.backend_counts.get(name,0)+1
            with sdpa_kernel(backends=[backend]):
                output=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.,is_causal=causal,
                    scale=self.scaling,enable_gqa=gqa)
        else:
            self.backend_counts['cpu_sdpa']=self.backend_counts.get('cpu_sdpa',0)+1
            output=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.,
                is_causal=causal,scale=self.scaling,enable_gqa=gqa)
        output=output.transpose(1,2).contiguous().view(b,t,self.num_heads*self.value_dim)
        return self.o_proj(output),None

    def spec(self):
        def shape(layer):return dict(in_features=layer.in_features,out_features=layer.out_features,bias=layer.bias is not None)
        def norm(layer):
            return None if isinstance(layer,nn.Identity) else dict(width=layer.weight.numel(),eps=layer.eps)
        return dict(heads=self.num_heads,kv_heads=self.num_key_value_heads,original_head_dim=self.original_head_dim,
            score_dim=self.head_dim,value_dim=self.value_dim,rope_indices=self.rope_indices.detach().cpu().tolist(),
            layer_idx=self.layer_idx,scaling=self.scaling,sliding_window=self.sliding_window,
            q=shape(self.q_proj),k=shape(self.k_proj),v=shape(self.v_proj),o=shape(self.o_proj),
            q_norm=norm(self.q_norm),k_norm=norm(self.k_norm),require_fused=self.require_fused)

    @classmethod
    def from_spec(cls,spec,device='cpu',dtype=torch.bfloat16):
        def linear(key):return nn.Linear(**spec[key],device=device,dtype=dtype).requires_grad_(False)
        def norm(key):
            n=spec[key];return None if n is None else HeadNorm(torch.ones(n['width'],device=device,dtype=dtype),n['eps'])
        result=cls(*(linear(k) for k in ('q','k','v','o')),heads=spec['heads'],kv_heads=spec['kv_heads'],
            original_head_dim=spec['original_head_dim'],rope_indices=spec['rope_indices'],layer_idx=spec['layer_idx'],
            scaling=spec['scaling'],sliding_window=spec['sliding_window'],q_norm=norm('q_norm'),k_norm=norm('k_norm'))
        result.require_fused=spec.get('require_fused',False)
        return result


class ReducedMLP(nn.Module):
    def __init__(self,gate,up,down,activation='silu'):
        super().__init__();self.gate_proj=gate;self.up_proj=up;self.down_proj=down
        self.activation=activation;self.act_fn=ACT2FN[activation]
    def forward(self,x):return self.down_proj(self.act_fn(self.gate_proj(x))*self.up_proj(x))
    def spec(self):
        return dict(hidden_size=self.up_proj.in_features,width=self.up_proj.out_features,activation=self.activation,
            gate_bias=self.gate_proj.bias is not None,up_bias=self.up_proj.bias is not None,down_bias=self.down_proj.bias is not None)
    @classmethod
    def from_spec(cls,spec,device='cpu',dtype=torch.bfloat16):
        d,m=spec['hidden_size'],spec['width']
        return cls(nn.Linear(d,m,bias=spec['gate_bias'],device=device,dtype=dtype),
            nn.Linear(d,m,bias=spec['up_bias'],device=device,dtype=dtype),
            nn.Linear(m,d,bias=spec['down_bias'],device=device,dtype=dtype),spec['activation']).requires_grad_(False)
