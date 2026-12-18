"""Write the trained emotion model as ONNX. usage: python training/export_emotion.py <checkpoint folder> <output folder>"""

import json
import sys
from pathlib import Path

import torch
from checkpoint import load_weights
from export_speaker import quantize
from train_emotion import ENCODER, EmotionModel
from transformers import AutoTokenizer


class OneLine(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        return self.model(input_ids, torch.ones_like(input_ids))


def main():
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    model = EmotionModel(ENCODER)
    load_weights(source, model)
    model.eval()
    full = out / "emotion-fp32.onnx"
    torch.onnx.export(
        OneLine(model), (torch.randint(10, 20000, (1, 70)),), str(full), dynamo=False, opset_version=17, input_names=["input_ids"],
        output_names=["emotion", "strength"], dynamic_axes={"input_ids": {1: "tokens"}},
    )  # fmt: skip
    # Ordinary 8-bit conversion changed up to one answer in five; block-wise weights changed none of 60.
    quantize(full, out / "emotion.onnx", ".")
    AutoTokenizer.from_pretrained(ENCODER).backend_tokenizer.save(str(out / "tokenizer.json"))
    (out / "emotion.json").write_text(json.dumps({"encoder": ENCODER, "temperature": 1.0}, indent=1) + "\n")
    import numpy as np
    import onnxruntime as ort

    for name in ("emotion-fp32.onnx", "emotion.onnx"):
        s = ort.InferenceSession(str(out / name))
        worst = 0.0
        for t in (12, 60, 190):
            x = torch.randint(10, 20000, (1, t))
            with torch.no_grad():
                want = model(x, torch.ones_like(x))[0].softmax(-1).numpy()
            z = s.run(None, {"input_ids": x.numpy()})[0]
            got = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
            worst = max(worst, float(np.abs(want - got).max()))
        print(
            name, (out / name).stat().st_size // 10**6, "MB, largest probability difference", round(worst, 4)
        )


if __name__ == "__main__":
    main()
