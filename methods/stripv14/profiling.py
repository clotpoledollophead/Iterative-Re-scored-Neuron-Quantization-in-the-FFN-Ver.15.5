"""Warm forward prefill/decode measurements, separate from likelihood-loop timing."""
import statistics,time
import torch
from methods.stripv11.stripv11_layers import tensor_bytes


@torch.no_grad()
def profile(model,token_source,shapes=((1,128),(1,512),(4,128)),warmup=3,repeats=9,decode_context=128):
    device=next(model.parameters()).device;cuda=device.type=='cuda';rows=[]
    source=token_source.to(device).reshape(-1)
    if not len(source):raise ValueError('Empty profiling token source')
    def tokens(n):return source.repeat((n+len(source)-1)//len(source))[:n]
    def measure(fn):
        for _ in range(warmup):fn()
        if cuda:torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device)
        times=[]
        for _ in range(repeats):
            if cuda:
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record();out=fn();b.record();b.synchronize();times.append(a.elapsed_time(b))
            else:
                start=time.perf_counter();out=fn();times.append(1000*(time.perf_counter()-start))
            del out
        return dict(median_forward_ms=statistics.median(times),min_forward_ms=min(times),max_forward_ms=max(times),
            repeat_ms=times,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
            timing='CUDA events' if cuda else 'CPU wall time',warmup=warmup,repeats=repeats)
    for batch,seq in shapes:
        ids=tokens(batch*seq).view(batch,seq);mask=torch.ones_like(ids)
        row=measure(lambda:model(input_ids=ids,attention_mask=mask,use_cache=False,logits_to_keep=1).logits)
        rows.append(dict(kind='prefill',batch=batch,sequence_length=seq,model_tensor_bytes=tensor_bytes(model),**row))
    if decode_context:
        ids=tokens(decode_context).view(1,-1)
        cache=model(input_ids=ids,use_cache=True,logits_to_keep=1).past_key_values
        token=tokens(1).view(1,1)
        def decode():
            cache.crop(decode_context)
            return model(input_ids=token,past_key_values=cache,use_cache=True,logits_to_keep=1).logits
        rows.append(dict(kind='decode',batch=1,context_length=decode_context,model_tensor_bytes=tensor_bytes(model),**measure(decode)))
    return dict(measurements=rows,conditions='Repeated guide tokens; final-token LM head; no full-test score; shared GPU possible')
