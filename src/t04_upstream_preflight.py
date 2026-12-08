"""E1 pinned upstream source verification, independent param count, CUDA backprop."""
from __future__ import annotations
import argparse,sys,time,json,traceback
from t04_common import GIT_COMMIT
from t04_model import import_upstream_xresnet
from t04_xresnet1d import independent_upstream_param_count

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);args=p.parse_args()
    import torch,psutil
    if not torch.cuda.is_available():raise RuntimeError('GPU_NOT_AVAILABLE')
    device=torch.device('cuda:0')
    print('T04_E1_GPU_STAGE=CUDA_DEVICE_SELECTION name='+torch.cuda.get_device_name(device),flush=True)
    rss_before=psutil.Process().memory_info().rss/1e6
    t=time.perf_counter()
    # Each preflight runs in a fresh Python process, so max_memory_allocated()
    # measures the peak without resetting CUDA allocator statistics. Avoid
    # reset_peak_memory_stats(0), which may fail in some Windows CUDA builds.
    print('T04_E1_GPU_STAGE=MODEL_CONSTRUCTION_CPU',flush=True)
    model=import_upstream_xresnet(args.repo)
    print('T04_E1_GPU_STAGE=MODEL_TRANSFER_CUDA',flush=True)
    model=model.to(device=device)
    port_count=sum(x.numel() for x in model.parameters())
    analytic_count=independent_upstream_param_count(input_channels=12,num_classes=2)
    if port_count!=analytic_count:raise RuntimeError('PORT_INDEPENDENT_COUNT_FAIL')
    print('T04_E1_PARAM_COUNT_PORT='+str(port_count),flush=True)
    print('T04_E1_PARAM_COUNT_INDEPENDENT_UPSTREAM_FORMULA='+str(analytic_count),flush=True)
    # Two examples allow the original BatchNorm1d head to train normally.
    model.train()
    print('T04_E1_GPU_STAGE=ALLOCATE_INPUT',flush=True)
    data=torch.zeros((2,12,5000),device=device,dtype=torch.float32)
    target=torch.zeros((2,2),device=device,dtype=torch.float32)
    optim=torch.optim.Adam(model.parameters(),lr=1e-3)
    optim.zero_grad(set_to_none=True)
    print('T04_E1_GPU_STAGE=FORWARD',flush=True)
    logits=model(data)
    if tuple(logits.shape)!=(2,2):raise RuntimeError('PORT_OUTPUT_SHAPE_WRONG')
    loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='sum')
    if not torch.isfinite(loss):raise RuntimeError('PORT_GPU_LOSS_NONFINITE')
    print('T04_E1_GPU_STAGE=BACKWARD',flush=True)
    loss.backward()
    if not any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
        raise RuntimeError('PORT_GPU_BACKWARD_NO_FINITE_GRAD')
    print('T04_E1_GPU_STAGE=OPTIMIZER_STEP',flush=True)
    optim.step();torch.cuda.synchronize(device)
    print('T04_E1_GPU_STAGE=MEASURE_MEMORY',flush=True)
    stats={'benchmark_commit':GIT_COMMIT,'port_parameters':port_count,'independent_formula_parameters':analytic_count,
           'one_batch_forward_backward':'PASS','batch_size':2,'device_name':torch.cuda.get_device_name(device),
           'torch':torch.__version__,'cuda':torch.version.cuda,
           'peak_vram_allocated_mb':torch.cuda.max_memory_allocated(device)/1e6,
           'peak_rss_mb':max(rss_before,psutil.Process().memory_info().rss/1e6),
           'runtime_s':time.perf_counter()-t}
    print('T04_E1_GPU_FORWARD_BACKWARD_PASS '+json.dumps(stats,sort_keys=True),flush=True)
    print('T04_PINNED_UPSTREAM_MODEL_IMPORT_PASS',flush=True)
    return 0
if __name__=='__main__':
    try:sys.exit(main())
    except Exception as e:
        print('T04_UPSTREAM_PREFLIGHT_FAIL='+type(e).__name__+': '+str(e),file=sys.stderr,flush=True)
        traceback.print_exc(file=sys.stderr)
        sys.exit(2)
