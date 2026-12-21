"""Measure peak memory of each onnx-community/chatterbox-ONNX (q4 LM) part in its own subprocess.

usage: python bench/chatterbox_memory.py
Writes bench/results/chatterbox_memory.json.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "chatterbox" / "onnx"
PARTS = [
    ("speech_encoder", "speech_encoder.onnx"),
    ("embed_tokens", "embed_tokens.onnx"),
    ("language_model_q4", "language_model_q4.onnx"),
    ("conditional_decoder", "conditional_decoder.onnx"),
]


def _measure_part(filename: str) -> dict[str, object]:
    import onnxruntime as ort

    from fullcast.memory import peak_mb

    path = MODEL_DIR / filename
    data_path = path.with_suffix(".onnx_data")
    disk_mb = (path.stat().st_size + (data_path.stat().st_size if data_path.exists() else 0)) / 1e6
    t0 = time.time()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.enable_cpu_mem_arena = False
    opts.log_severity_level = 3
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    peak = peak_mb()
    inputs = [i.name for i in sess.get_inputs()]
    outputs = [o.name for o in sess.get_outputs()]
    return {
        "file": filename,
        "disk_mb": round(disk_mb, 1),
        "load_seconds": round(time.time() - t0, 2),
        "peak_mb": round(peak, 1),
        "inputs": inputs,
        "outputs": outputs,
    }


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--part":
        print(json.dumps(_measure_part(sys.argv[2])))
        return

    import psutil

    vm = psutil.virtual_memory()
    results: dict[str, object] = {}
    for name, fname in PARTS:
        print(f"Measuring {name} ({fname})...", flush=True)
        done = subprocess.run(
            [sys.executable, __file__, "--part", fname],
            check=True,
            capture_output=True,
            text=True,
        )
        row = json.loads(done.stdout.strip().splitlines()[-1])
        results[name] = row
        print(name, row, flush=True)

    max_single = max(float(v["peak_mb"]) for v in results.values())  # type: ignore[index]
    sum_all = sum(float(v["peak_mb"]) for v in results.values())  # type: ignore[index]
    fits_low = max_single < 700.0
    fits_fast = max_single < 1200.0
    out = {
        "date": time.strftime("%Y-%m-%d"),
        "machine": f"{os.cpu_count()} cores, {platform.machine()}, {platform.system()} ({platform.processor()})",
        "ram_total_gb": round(vm.total / 1e9, 2),
        "ram_available_gb_before": round(vm.available / 1e9, 2),
        "model": "onnx-community/chatterbox-ONNX (q4 language model)",
        "limits_mb": {"low_memory": 700, "fast": 1200},
        "max_single_part_peak_mb": round(max_single, 1),
        "sum_of_part_peaks_mb": round(sum_all, 1),
        "fits_low_memory_mode": fits_low,
        "fits_fast_mode": fits_fast,
        "parts": results,
    }
    out_path = ROOT / "bench/results/chatterbox_memory.json"
    out_path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print("saved", out_path)


if __name__ == "__main__":
    main()
