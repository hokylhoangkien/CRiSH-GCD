"""One supported training protocol: CRiSH or its matched baseline control."""
from dataclasses import asdict
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAIN_KMEANS_SHA = 'f7f36bd1cb4e3a761d73d584866d0a9c6b4d2805'


def load_config(path, *, eval_every_epochs=None):
    cfg = json.loads(Path(path).read_text())
    if cfg.get('baseline_family') != 'selex':
        raise ValueError('This release supports baseline_family=selex only')
    from selex_runtime.config import validate_config
    return validate_config(cfg, eval_every_epochs=eval_every_epochs)


def paths():
    data = Path(os.environ.get('GCD_DATA_ROOT', ROOT/'datasets')).expanduser().resolve()
    weights = Path(os.environ.get('GCD_WEIGHTS_ROOT', ROOT/'weights')).expanduser().resolve()
    runs = Path(os.environ.get('GCD_RUNS_ROOT', ROOT/'runs')).expanduser().resolve()
    return data, weights, runs


def choose_device(torch, requested='auto'):
    if requested == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if requested == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    if requested == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS requested but unavailable')
    return torch.device(requested)


def code_fingerprint():
    import hashlib
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for directory in ('gcd_runtime', 'crish', 'selex_runtime')
            for p in sorted((ROOT/directory).glob('*.py'))}
