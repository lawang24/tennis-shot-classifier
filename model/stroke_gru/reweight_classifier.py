"""Write another checkpoint's weights into an exported classifier.onnx without torch.

`export_browser.py` exports the GRU with torch. This tool reuses one such graph for a second
checkpoint of the same architecture and class order. It first proves the weight layout: every
tensor of the template checkpoint, mapped to ONNX layout, must occur exactly once in the
template graph. Those bytes are then replaced in place.

The December 6 GridTrackNet release was built from the December 3 graph:

    git show 402b14d:model/stroke_gru/browser-assets/classifier.onnx > /tmp/template.onnx
    python -m model.stroke_gru.reweight_classifier /tmp/template.onnx \\
        trained-models/fused-four-retrain-20261130/selections/06f2768c08f09de0833cca492bab95383b6799eb226ae924ca9f9d2852d91ff4/joints_ball_racket.pt \\
        trained-models/gridtracknet-four-class-20261206/joints_ball_racket.pt \\
        model/stroke_gru/browser-assets/classifier.onnx
"""
import argparse
from collections import OrderedDict
from pathlib import Path
import pickle
import zipfile

import numpy as np


def _rebuild_tensor(storage, offset, size, stride, *_):
    data, dtype = storage
    flat = np.frombuffer(data, dtype)
    return np.lib.stride_tricks.as_strided(flat[offset:], size, [s * flat.itemsize for s in stride]).copy()


def load_checkpoint(path):
    """Read a float32 `torch.save` checkpoint's classes, fused flag and state dict."""
    archive = zipfile.ZipFile(path)
    prefix = archive.namelist()[0].split("/")[0]

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            allowed = {("torch._utils", "_rebuild_tensor_v2"): _rebuild_tensor,
                       ("torch", "FloatStorage"): np.float32,
                       ("collections", "OrderedDict"): OrderedDict}
            if (module, name) not in allowed:
                raise pickle.UnpicklingError(f"Unexpected object in checkpoint: {module}.{name}")
            return allowed[module, name]

        def persistent_load(self, pid):
            _, dtype, key, _, _ = pid
            return archive.read(f"{prefix}/data/{key}"), dtype

    with archive.open(f"{prefix}/data.pkl") as handle:
        return Unpickler(handle).load()


def onnx_layout(state):
    """torch GRU gates are ordered (r, z, n); ONNX GRU gates are (z, r, h)."""
    def zrh(array):
        r, z, n = np.split(array, 3)
        return np.concatenate([z, r, n])
    tensors = {
        "W": zrh(state["gru.weight_ih_l0"])[None],
        "R": zrh(state["gru.weight_hh_l0"])[None],
        "B": np.concatenate([zrh(state["gru.bias_ih_l0"]), zrh(state["gru.bias_hh_l0"])])[None],
        "classifier.weight": state["classifier.weight"],
        "classifier.bias": state["classifier.bias"],
    }
    return {name: np.ascontiguousarray(value, "<f4").tobytes() for name, value in tensors.items()}


def reweight(template_graph, template_checkpoint, checkpoint):
    graph = bytearray(template_graph)
    old, new = load_checkpoint(template_checkpoint), load_checkpoint(checkpoint)
    if tuple(old["classes"]) != tuple(new["classes"]) or old["fused"] is not new["fused"]:
        raise ValueError("Checkpoints differ in class order or feature set")
    old_bytes, new_bytes = onnx_layout(old["state_dict"]), onnx_layout(new["state_dict"])
    for name, raw in old_bytes.items():
        if graph.count(raw) != 1:
            raise ValueError(f"Template graph does not hold {name} exactly once")
    for name, raw in old_bytes.items():
        start = graph.index(raw)
        graph[start:start + len(raw)] = new_bytes[name]
    return bytes(graph)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("template_graph", type=Path)
    parser.add_argument("template_checkpoint", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    graph = reweight(args.template_graph.read_bytes(), args.template_checkpoint, args.checkpoint)
    args.output.write_bytes(graph)


if __name__ == "__main__":
    main()
