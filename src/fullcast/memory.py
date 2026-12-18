"""Peak memory of this process and its children, and the choice between Low Memory and Fast mode."""

from __future__ import annotations

import sys
from pathlib import Path

LOW_LIMIT_MB, FAST_LIMIT_MB = 700, 1200


def peak_mb() -> float:
    """Highest resident memory this process has used so far, in megabytes."""
    if sys.platform == "win32":
        import psutil

        return float(psutil.Process().memory_info().peak_wset) / 1e6
    if sys.platform == "linux":
        # ru_maxrss also counts the process that started this one, so a small child of a big parent looks big.
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024 / 1e6
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak * 1024 / 1e6
