"""Voice similarity with WeSpeaker's ResNet34 (VoxCeleb, CC-BY 4.0). It compares; it never clones."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def resample(audio: NDArray[np.float32], rate: int, to: int = 16000) -> NDArray[np.float32]:
    if rate == to:
        return audio
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(rate, to)
    return np.asarray(resample_poly(audio, to // g, rate // g), dtype=np.float32)


class VoicePrint:
    def __init__(self, model: Path, threads: int = 1):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])

    def embed(self, audio: NDArray[np.float32], rate: int = 24000) -> NDArray[np.float32]:
        """A unit vector describing the voice. Clips under about a second are repeated to fill one."""
        import kaldi_native_fbank as knf

        wave = resample(audio, rate)
        if len(wave) < 16000:
            wave = np.tile(wave, int(np.ceil(16000 / max(1, len(wave)))))
        opts = knf.FbankOptions()
        opts.frame_opts.samp_freq = 16000
        opts.frame_opts.dither = 0
        opts.frame_opts.window_type = "hamming"
        opts.mel_opts.num_bins = 80
        opts.energy_floor = 0
        fbank = knf.OnlineFbank(opts)
        fbank.accept_waveform(16000, (wave * 32768).tolist())
        fbank.input_finished()
        feats = np.stack([fbank.get_frame(i) for i in range(fbank.num_frames_ready)]).astype(np.float32)
        feats -= feats.mean(0, keepdims=True)
        (e,) = self.session.run(None, {self.session.get_inputs()[0].name: feats[None]})
        v = np.asarray(e, dtype=np.float32).reshape(-1)
        return np.asarray(v / np.linalg.norm(v), dtype=np.float32)


def similarity(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
