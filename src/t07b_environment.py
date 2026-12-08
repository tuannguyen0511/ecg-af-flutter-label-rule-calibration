"""Dependency preflight (strictly offline; no installations)."""
import importlib,sys
print('T07B_PYTHON='+sys.version.split()[0],flush=True)
for name in ('numpy','h5py','yaml'):
 try:
  m=importlib.import_module(name)
 except ImportError as e:
  print('T07B_ENV_MISSING_MODULE='+name+' error='+str(e),flush=True)
  sys.exit(2)
 print('T07B_ENV_MODULE='+name+' version='+str(getattr(m,'__version__','PRESENT')),flush=True)
print('T07B_ENVIRONMENT_PASS',flush=True)
