"""Shared paths. Override any of them with environment variables; defaults live inside the repo."""
import os
from pathlib import Path

REPO      = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("DATA_ROOT", REPO / "data" / "climatebench")) 
RUNS_ROOT = Path(os.environ.get("RUNS_ROOT", REPO / "runs"))                   
RESULTS   = REPO / "results"                                                  
CONFIG    = REPO / "config"

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import REPO, RUNS_ROOT, RESULTS, DATA_ROOT, jcm_bc_dir, jcm_source_dir

def jcm_bc_dir(res="t30"):
    """SPEEDY boundary-condition folder inside the installed jax-gcm package (no hard-coded path)."""
    from importlib.resources import files
    return Path(str(files("jcm") / "data" / "bc" / res / "clim"))

def jcm_source_dir():
    """Folder of the installed jax-gcm checkout (for recording its git commit)."""
    import jcm
    return Path(jcm.__file__).resolve().parents[1]