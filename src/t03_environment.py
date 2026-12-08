"""Offline dependency preflight used by Windows T03 wrapper."""
import sys
import platform
if sys.version_info < (3,10):
    raise SystemExit('PYTHON_VERSION_BELOW_3_10')
import numpy, pandas, wfdb
print('PYTHON='+sys.version.split()[0]+' OS='+platform.platform())
print('NUMPY='+numpy.__version__+' PANDAS='+pandas.__version__+' WFDB='+wfdb.__version__)
