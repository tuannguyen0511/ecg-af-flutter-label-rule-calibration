"""E1 environment preflight in dedicated venv only, no downloads."""
import sys,platform,importlib
from pathlib import Path
if sys.version_info[:3]!=(3,11,9):
    raise RuntimeError('E1_PYTHON_PIN_MISMATCH expected=3.11.9 actual='+sys.version.split()[0])
if sys.prefix==sys.base_prefix or Path(sys.prefix).name.lower()!='.venv_t04':
    raise RuntimeError('E1_REQUIRES_DEDICATED_DOT_VENV_T04')
mods={}
for m in ('numpy','pandas','scipy','sklearn','wfdb','torch','psutil','yaml'):
    try:
        mod=importlib.import_module(m);mods[m]=getattr(mod,'__version__','present')
    except Exception as e:raise RuntimeError('ENVIRONMENT_MODULE_MISSING '+m+': '+str(e)) from e
for m,expected in {'numpy':'2.4.6','pandas':'3.1.1','scipy':'1.17.1','wfdb':'4.3.1'}.items():
    if mods[m]!=expected:raise RuntimeError('E1_PINNED_VERSION_MISMATCH '+m+' expected='+expected+' actual='+mods[m])
import torch
print('PROJECT_ID=NCHU_5090_A03 TASK_ID=T04 ENV_ADDENDUM=E1',flush=True)
print('T04_ENVIRONMENT Python='+sys.version.split()[0]+' OS='+platform.platform()+' venv='+sys.prefix+' modules='+str(mods),flush=True)
print('TORCH_VERSION='+str(torch.__version__),flush=True)
print('TORCH_CUDA_VERSION='+str(torch.version.cuda),flush=True)
print('TORCH_CUDA_AVAILABLE='+str(torch.cuda.is_available()),flush=True)
if not torch.cuda.is_available():raise RuntimeError('E1_CUDA_NOT_AVAILABLE')
name=torch.cuda.get_device_name(0)
arch=torch.cuda.get_arch_list()
print('TORCH_GPU_NAME='+name,flush=True)
print('TORCH_CUDA_ARCH_LIST='+str(arch),flush=True)
if '5090' not in name:raise RuntimeError('E1_GPU_EXPECTED_RTX5090_NOT_FOUND')
if 'sm_120' not in arch:raise RuntimeError('E1_CUDA_SM120_MISSING')
if torch.version.cuda is None or tuple(map(int,torch.version.cuda.split('.')[:2]))<(12,8):
    raise RuntimeError('E1_CUDA_BUILD_BELOW_12_8')
print('T04_ENVIRONMENT_PASS',flush=True)
