"""Write the trained speaker model as ONNX files that run without PyTorch.

usage: python training/export_speaker.py <checkpoint folder> <output folder>
Writes speaker.onnx (8-bit weights), speaker-fp32.onnx (for comparison), tokenizer.json and speaker.json.
"""

import json
import re
import sys
from pathlib import Path

import torch
from checkpoint import load_weights
from onnxruntime.quantization import QuantType, quantize_dynamic
from speaker_model import ENCODER, SpeakerModel, make_tokenizer, marker_ids

from fullcast.speakers.evidence import FEATURES


def quantize(full: Path, target: Path, delicate_part: str = "mlp/Wo") -> None:
    """8-bit weights for everything, in two ways.

    The output projections of the feed-forward blocks see inputs with extreme outliers. Quantising those
    inputs with one scale cost 4 points of accuracy, so these layers get block-wise weights instead.
    """
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import (
        DefaultWeightOnlyQuantConfig,
        MatMulNBitsQuantizer,
    )

    model = onnx.load(str(full))
    weights = {i.name for i in model.graph.initializer}
    layers = [n.name for n in model.graph.node if n.op_type == "MatMul" and n.input[1] in weights]
    delicate = [n for n in layers if re.search(delicate_part, n)]
    config = DefaultWeightOnlyQuantConfig(block_size=128, is_symmetric=True, accuracy_level=4, bits=8)
    q = MatMulNBitsQuantizer(
        model, nodes_to_exclude=[n for n in layers if n not in delicate], algo_config=config
    )
    q.process()
    half = target.with_suffix(".half.onnx")
    q.model.save_model_to_file(str(half))
    quantize_dynamic(
        str(half),
        str(target),
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["MatMul", "Gather"],
    )
    half.unlink()


def main():
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    tok, vocab, _ = make_tokenizer()
    model = SpeakerModel(marker_ids(vocab), ENCODER)
    load_weights(source, model)
    model.eval()
    t, n, k = 90, 5, 7
    example = (
        torch.randint(10, 20000, (t,)), torch.arange(n) * 9 + 30, torch.arange(n) * 9 + 35, torch.arange(k) * 3 + 1,
        torch.rand(n, k, len(FEATURES)),
    )  # fmt: skip
    full = out / "speaker-fp32.onnx"
    torch.onnx.export(
        model, example, str(full), dynamo=False, opset_version=17, do_constant_folding=True,
        input_names=["input_ids", "opens", "closes", "slots", "features"], output_names=["scores", "pair"],
        dynamic_axes={"input_ids": {0: "tokens"}, "opens": {0: "lines"}, "closes": {0: "lines"}, "slots": {0: "people"},
                      "features": {0: "lines", 1: "people"}, "scores": {0: "lines", 1: "people"}, "pair": {0: "lines"}},
    )  # fmt: skip
    quantize(full, out / "speaker.onnx")
    tok.backend_tokenizer.save(str(out / "tokenizer.json"))
    (out / "speaker.json").write_text(
        json.dumps({"encoder": ENCODER, "features": list(FEATURES), "checkpoint": source.name}, indent=1)
    )

    import numpy as np
    import onnxruntime as ort

    for name in ("speaker-fp32.onnx", "speaker.onnx"):
        s = ort.InferenceSession(str(out / name))
        worst = 0.0
        for t2, n2, k2 in ((60, 1, 2), (333, 9, 20), (700, 14, 12)):
            x = (
                torch.randint(10, 20000, (t2,)),
                torch.arange(n2) * 3 + 10,
                torch.arange(n2) * 3 + 12,
                torch.arange(k2) + 1,
                torch.rand(n2, k2, len(FEATURES)),
            )
            with torch.no_grad():
                want = model(*x)[0].numpy()
            got = s.run(None, {i.name: v.numpy() for i, v in zip(s.get_inputs(), x, strict=True)})[0]
            worst = max(worst, float(np.abs(want - got).max()))
        print(name, (out / name).stat().st_size // 10**6, "MB, largest score difference", round(worst, 4))


if __name__ == "__main__":
    main()
