"""Write the trained speaker model as ONNX files that run without PyTorch.

usage: python training/export_speaker.py <checkpoint.pt> <output folder>
Writes speaker.onnx (8-bit weights), speaker-fp32.onnx (for comparison), tokenizer.json and speaker.json.
"""

import json
import sys
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from speaker_model import ENCODER, SpeakerModel, make_tokenizer

from fullcast.speakers.evidence import FEATURES


def main():
    checkpoint, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    tok, _, _ = make_tokenizer()
    model = SpeakerModel(ENCODER, len(tok))
    state = torch.load(checkpoint, weights_only=True)
    state = state.get("model", state)
    model.load_state_dict({k: v.float() for k, v in state.items()})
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
    quantize_dynamic(
        str(full),
        str(out / "speaker.onnx"),
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["MatMul", "Gather"],
    )
    tok.backend_tokenizer.save(str(out / "tokenizer.json"))
    (out / "speaker.json").write_text(
        json.dumps({"encoder": ENCODER, "features": list(FEATURES), "checkpoint": checkpoint.name}, indent=1)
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
