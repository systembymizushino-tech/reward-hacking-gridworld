"""Library versions recorded into every results file."""
import platform
import sys


def library_versions():
    import gymnasium
    import numpy
    out = {"python": sys.version.split()[0], "platform": platform.platform(),
           "gymnasium": gymnasium.__version__, "numpy": numpy.__version__}
    try:
        import stable_baselines3
        import torch
        out["stable_baselines3"] = stable_baselines3.__version__
        out["torch"] = torch.__version__
    except (ImportError, OSError) as e:  # scripted baselines don't need torch
        out["torch_unavailable"] = f"{type(e).__name__}: {e}"[:200]
    return out
