"""Exact global INT4-channel budget with layer-adaptive, bounded allocation."""
import math


def allocate(widths,priorities,fraction=.5,min_channels=64,group_size=64,round_target=False):
    if not widths or len(widths)!=len(priorities) or any(m<2 for m in widths):
        raise ValueError('Need one valid width and priority per MLP')
    if not 0<fraction<1 or min_channels<1 or group_size<1:
        raise ValueError('Invalid global budget settings')
    if any(not math.isfinite(float(v)) or v<0 for v in priorities):
        raise ValueError('Allocation priorities must be finite and nonnegative')
    total=sum(widths);raw=total*fraction;target=round(raw)
    if not round_target and not math.isclose(raw,target,abs_tol=1e-9,rel_tol=0):
        raise ValueError('The requested exact global fraction is not an integer channel count')
    lower=[min(min_channels,m//2) for m in widths]
    upper=[m-lo for m,lo in zip(widths,lower)]
    if not sum(lower)<=target<=sum(upper):
        raise ValueError('Global budget is incompatible with nonempty branch bounds')
    unit=group_size
    lo=[math.ceil(v/unit) for v in lower];hi=[v//unit for v in upper]
    if target%unit or any(a>b for a,b in zip(lo,hi)) or not sum(lo)<=target//unit<=sum(hi):
        unit=1;lo=lower;hi=upper
    goal=target//unit
    uniform=not any(priorities)
    weights=[1.0 if uniform else max(float(v),1e-12) for v in priorities]
    def shares(scale):return [min(b,max(a,scale*w)) for a,b,w in zip(lo,hi,weights)]
    left=0.0;right=1.0
    while sum(shares(right))<goal:right*=2
    for _ in range(120):
        mid=(left+right)/2
        if sum(shares(mid))<goal:left=mid
        else:right=mid
    continuous=shares((left+right)/2)
    values=[min(b,max(a,math.floor(v))) for v,a,b in zip(continuous,lo,hi)]
    remainder=goal-sum(values)
    order=sorted(range(len(values)),key=lambda i:(-(continuous[i]-values[i]),-weights[i],i))
    while remainder:
        progress=False
        for i in order:
            if values[i]<hi[i]:values[i]+=1;remainder-=1;progress=True
            if not remainder:break
        if not progress:raise AssertionError('Unable to satisfy exact channel budget')
    result=[v*unit for v in values]
    assert sum(result)==target
    assert all(a<=k<=b for k,a,b in zip(result,lower,upper))
    return result,dict(total_channels=total,target_int4_channels=target,
        assigned_int4_channels=sum(result),assigned_bf16_channels=total-sum(result),
        requested_fraction=fraction,actual_fraction=sum(result)/total,
        allocation_unit=unit,uniform_fallback=uniform,target_rounding="nearest_channel" if round_target else "exact")


def retry_plans(widths, priorities, planned, min_channels, unit):
    """Yield plans for the unconverted suffix, preserving its exact total."""
    yield planned
    if len(widths) == 1:
        return
    def lower(m):
        return math.ceil(min(min_channels, m // 2) / unit) * unit
    capacity = sum((m - lower(m)) // unit * unit for m in widths[1:])
    target = sum(planned)
    floor = max(lower(widths[0]), target - capacity)
    count = planned[0]
    while count > floor:
        # Reduce by roughly 25%, always trying the smallest feasible width.
        count = max(floor, (3 * count // (4 * unit)) * unit)
        suffix, _ = allocate(widths[1:], priorities[1:],
                             (target - count) / sum(widths[1:]), min_channels, unit)
        assert count + sum(suffix) == target
        yield [count, *suffix]
