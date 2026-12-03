"""Verify vendored SelEx; no clone, Slurm command or source mutation."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selex_runtime.reference import verify_reference
print(verify_reference())
