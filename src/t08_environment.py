"""T08 offline environment preflight; no waveform or model access."""
import sys
import numpy, scipy, h5py, wfdb, torch, yaml

print(sys.version, flush=True)
print("VERSIONS", numpy.__version__, scipy.__version__, h5py.__version__, wfdb.__version__, torch.__version__, flush=True)
print("CUDA", torch.cuda.is_available(), flush=True)
print("T08_ENVIRONMENT_PASS", flush=True)
