"""T11B HF1: deterministic CPU execution of adaptive max pooling when CUDA gradients are needed."""
from contextlib import contextmanager
from functools import wraps
import torch
import torch.nn.functional as F

NAMES=('adaptive_max_pool1d','adaptive_max_pool2d')

def pool_wrapper(original, *, force_cpu=False):
    @wraps(original)
    def wrapped(input, *args, **kwargs):
        if not ((input.is_cuda or force_cpu) and torch.is_grad_enabled() and input.requires_grad):
            return original(input,*args,**kwargs)
        # Both copies are autograd operations. No detach, no custom backward,
        # no modification to pooling parameters, indices, or state_dict.
        result=original(input.to('cpu'),*args,**kwargs)
        if isinstance(result,tuple):
            return tuple(t.to(input.device) for t in result)
        return result.to(input.device)
    return wrapped

@contextmanager
def deterministic_pooling():
    originals={name:getattr(F,name) for name in NAMES}
    try:
        for name,fn in originals.items():setattr(F,name,pool_wrapper(fn))
        yield
    finally:
        for name,fn in originals.items():setattr(F,name,fn)

def summed_bce(logits,targets):
    if logits.ndim!=2 or logits.shape!=targets.shape or logits.shape[1]!=2:
        raise RuntimeError('T11B_BCE_SHAPE')
    return F.binary_cross_entropy_with_logits(logits,targets,reduction='none').mean(dim=0).sum()

def require_strict():
    if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
        raise RuntimeError('T11B_STRICT_DETERMINISM_DISABLED')

def cuda_pool_smoke():
    """Compare forward CUDA original and routed forward/backward, including ties."""
    require_strict()
    for name,shape,size in [(NAMES[0],(2,3,8),1),(NAMES[1],(2,3,1,8),(1,1))]:
        fn=getattr(F,name)
        # Deliberate ties at maxima: test exact index selection too.
        x=torch.tensor([0.,4.,4.,1.,-1.,3.,3.,2.],device='cuda').repeat(6).reshape(shape)
        with torch.no_grad():ref,ref_idx=fn(x,size,return_indices=True)
        grads=[]
        with deterministic_pooling():
            for _ in range(2):
                v=x.clone().requires_grad_(True); y,idx=getattr(F,name)(v,size,return_indices=True)
                if not (torch.equal(y,ref) and torch.equal(idx,ref_idx)):raise RuntimeError('T11B_POOL_FORWARD_MISMATCH '+name)
                y.sum().backward(); grads.append(v.grad.detach().clone())
        cpu=x.cpu().requires_grad_(True);fn(cpu,size).sum().backward()
        if not (torch.equal(grads[0],grads[1]) and torch.equal(grads[0].cpu(),cpu.grad)):
            raise RuntimeError('T11B_POOL_GRADIENT_MISMATCH '+name)
    print('T11B_HF1_CUDA_POOL_FORWARD_BACKWARD_PASS=YES STRICT_DETERMINISM=YES',flush=True)
