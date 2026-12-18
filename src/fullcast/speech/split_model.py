"""Cut the Kokoro voice model into two files at the point where it has planned the melody.

``plan``   phonemes + voice -> durations, pitch curve, loudness curve, text features
``render`` those + voice -> audio

Nothing is retrained or changed. The cut does two jobs: only one part is in memory at a time, and the
pitch and loudness curves can be edited in between, which changes melody without processing the audio.
"""

from __future__ import annotations

from pathlib import Path

FEATURES = "/encoder/MatMul_1_output_0"
PITCH = "/encoder/Reshape_output_0"
LOUDNESS = "/encoder/Reshape_1_output_0"


def split(source: Path, plan: Path, render: Path) -> None:
    import onnx
    from onnx import TensorProto, helper
    from onnx.utils import Extractor

    model = onnx.load(str(source))
    durations = _duration_output(model)
    known = {v.name for v in model.graph.value_info}
    for name, kind in (
        (FEATURES, TensorProto.FLOAT),
        (PITCH, TensorProto.FLOAT),
        (LOUDNESS, TensorProto.FLOAT),
        (durations, None),
    ):
        if name not in known:
            if kind is None:
                model.graph.value_info.append(helper.make_empty_tensor_value_info(name))
            else:
                shape = [1, 512, None] if name == FEATURES else [1, None]
                model.graph.value_info.append(helper.make_tensor_value_info(name, kind, shape))
    extractor = Extractor(model)
    style = next(i.name for i in model.graph.input if i.name == "style")
    tokens = next(i.name for i in model.graph.input if i.name in ("tokens", "input_ids"))
    speed = next(i.name for i in model.graph.input if i.name == "speed")
    first = extractor.extract_model([tokens, style, speed], [FEATURES, PITCH, LOUDNESS, durations])
    second = extractor.extract_model([FEATURES, PITCH, LOUDNESS, style], [model.graph.output[0].name])
    for part, names in ((first, ["features", "pitch", "loudness", "durations"]), (second, ["audio"])):
        for old, new in zip([o.name for o in part.graph.output], names, strict=True):
            _rename(part, old, new)
    for old, new in ((FEATURES, "features"), (PITCH, "pitch"), (LOUDNESS, "loudness")):
        _rename(second, old, new)
    _rename(first, tokens, "tokens")
    onnx.save(first, str(plan))
    onnx.save(second, str(render))


def _duration_output(model) -> str:  # type: ignore[no-untyped-def]
    """The per-phoneme frame counts: the rounded, clipped durations that build the alignment."""
    made = {o: n for n in model.graph.node for o in n.output}
    start = next(n for n in model.graph.node if n.name == "/encoder/Div")
    name = str(start.output[0])
    for _ in range(4):
        user = next(
            (
                n
                for n in model.graph.node
                if name in n.input and n.op_type in ("Round", "Clip", "Max", "Cast")
            ),
            None,
        )
        if user is None:
            break
        name = str(user.output[0])
    assert name in made
    return name


def _rename(model, old: str, new: str) -> None:  # type: ignore[no-untyped-def]
    for n in model.graph.node:
        for seq in (n.input, n.output):
            for i, x in enumerate(seq):
                if x == old:
                    seq[i] = new
    for v in (*model.graph.input, *model.graph.output):
        if v.name == old:
            v.name = new
