"""Preflight dependency probe; never changes the virtual environment."""
import sys,importlib.metadata
import numpy,scipy,matplotlib,PIL,wfdb
print('T10C_R1_ENV',sys.version.split()[0],numpy.__version__,scipy.__version__,matplotlib.__version__,PIL.__version__,wfdb.__version__,flush=True)
try:
    import pypdfium2
    v=importlib.metadata.version('pypdfium2')
    if v!='5.8.0':raise ImportError('PDFium version '+v)
    print('T10C_R1_PDFIUM_PASS',v,flush=True)
except ImportError as e:
    print('T10C_R1_PDFIUM_TEMP_INSTALL_REQUIRED',str(e),flush=True);sys.exit(10)
