"""Read-only T07 Python environment verification. No install, no network, no -c quoting."""
import importlib,shutil,sys
print('T07_PYTHON='+sys.version.split()[0],flush=True)
failed=[]
for name in ('numpy','scipy','h5py','yaml'):
 try:
  m=importlib.import_module(name)
  print('T07_PYTHON_MODULE='+name+' version='+str(getattr(m,'__version__','present')),flush=True)
 except Exception as e:
  failed.append(name)
  print('T07_MISSING_PACKAGE='+name+' detail='+str(e),flush=True)
exe=shutil.which('curl.exe')
print('T07_CURL_EXE='+str(exe or 'MISSING'),flush=True)
if not exe:failed.append('curl.exe')
if failed:
 print('T07_ENVIRONMENT_BLOCKED missing='+','.join(failed)+'; no automatic pip or installer permitted',flush=True)
 sys.exit(2)
print('T07_ENVIRONMENT_PASS',flush=True)
