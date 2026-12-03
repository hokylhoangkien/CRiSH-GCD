"""Bounded SelEx real-image CUDA preflight; never downloads inputs."""
import json
from pathlib import Path
import sys
from .config import load_config

if __name__ == '__main__':
    cfg = load_config(sys.argv[1])
    if cfg.get('baseline_family') != 'selex':
        raise ValueError('Historical Hyp-SelEx is not distributed')
    from selex_runtime.preflight import preflight
    result = preflight(cfg)
    Path(sys.argv[2], 'readiness.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
