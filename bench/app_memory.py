"""Measure peak memory of the local web app server in a fresh process.

usage: python bench/app_memory.py
Writes bench/results/app_memory.json.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _measure_once() -> dict[str, object]:
    from fullcast.app.server import create_server
    from fullcast.memory import peak_mb

    with tempfile.TemporaryDirectory() as tmp:
        server = create_server(port=0, dist_dir=ROOT / "web" / "dist", data_root=Path(tmp) / "projects")
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as resp:
                resp.read()
            payload = json.dumps(
                {
                    "title": "Memory Check",
                    "author": "Tester",
                    "text": "CHAPTER I\n\n“Hello,” said Alice.\n\n“Hi,” said Bob.\n",
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/import",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                resp.read()
            return {"peak_mb": round(peak_mb()), "port_tested": port}
        finally:
            server.shutdown()
            server.server_close()


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        print(json.dumps(_measure_once()))
        return
    done = subprocess.run([sys.executable, __file__, "--one"], check=True, capture_output=True, text=True)
    res = json.loads(done.stdout)
    out = {
        "date": time.strftime("%Y-%m-%d"),
        "machine": f"{os.cpu_count()} cores, {platform.machine()}, {platform.system()} ({platform.processor()})",
        "peak_mb": res["peak_mb"],
    }
    (ROOT / "bench/results/app_memory.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
