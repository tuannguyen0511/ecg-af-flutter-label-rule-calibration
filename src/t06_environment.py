"""T06 venv version probe; script avoids PowerShell 5.1 native -c quoting."""
import sys,platform
import numpy,matplotlib,yaml,scipy
try:
 import psutil
 mem=psutil.Process().memory_info().rss/1e6
except ImportError:
 mem=float('nan')
print('T06_PYTHON='+sys.version.split()[0],flush=True)
print('T06_ENVIRONMENT numpy='+numpy.__version__+' scipy='+scipy.__version__+
      ' matplotlib='+matplotlib.__version__+' PyYAML='+yaml.__version__+
      ' platform='+platform.platform()+' rss_mb='+str(round(mem,3)),flush=True)
