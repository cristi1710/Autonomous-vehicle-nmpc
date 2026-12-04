import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import casadi
import numpy

from config import NMPC

def environment_info():
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "processor": platform.processor() or "not reported",
        "casadi_version": casadi.__version__,
        "numpy_version": numpy.__version__,
        "solver": "IPOPT via CasADi Opti",
        "nmpc_dt_s": NMPC.dt,
        "nmpc_default_horizon": NMPC.horizon,
        "note": (
            "Solver timings depend on CPU, OS, library builds and load; "
            "simulation does not establish hard real-time guarantees."
        ),
    }

def save_environment(path="outputs/environment.json"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(environment_info(), indent=2), encoding="utf-8")
