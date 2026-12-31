"""Build two deterministic projection graphs. Never rewrite the candidate or its encoder."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .assets import HEADS, PROFILE, RUNTIME, SOURCE, WIDTH, digest, linear_params, locks


def graph(name, weight, bias, revision, sha):
    output = "sparse_weights" if name == "sparse" else "colbert_projection"
    size = HEADS[name]
    if weight.shape != (size, WIDTH) or bias.shape != (size,):
        raise ValueError("Unexpected projection shape")
    if any(x.dtype != np.float32 or not np.isfinite(x).all() for x in (weight, bias)):
        raise ValueError("Expected finite fp32 parameters")
    nodes = [
        helper.make_node("MatMul", ["token_embeddings", "weight_t"], ["product"]),
        helper.make_node("Add", ["product", "bias"], ["linear" if name == "sparse" else output]),
    ]
    if name == "sparse":
        nodes.append(helper.make_node("Relu", ["linear"], [output]))
    axes = ["batch", "sequence"]
    body = helper.make_graph(
        nodes,
        f"bge-m3-{name}",
        [helper.make_tensor_value_info("token_embeddings", TensorProto.FLOAT, [*axes, WIDTH])],
        [helper.make_tensor_value_info(output, TensorProto.FLOAT, [*axes, size])],
        [numpy_helper.from_array(weight.T.copy(), "weight_t"), numpy_helper.from_array(bias, "bias")],
    )
    model = helper.make_model(
        body, producer_name="Starlings", ir_version=9, opset_imports=[helper.make_opsetid("", 17)]
    )
    helper.set_model_props(model, {"source": f"BAAI/bge-m3@{revision}/{name}_linear.pt", "sha256": sha})
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString(deterministic=True)


def export(snapshot, out):
    profile, source = locks()
    params = linear_params(snapshot)
    out.mkdir(parents=True, exist_ok=False)
    files = []
    for name, entry in zip(HEADS, source["files"], strict=True):
        w, b = params[name]
        data = graph(name, w.numpy(), b.numpy(), source["revision"], entry["sha256"])
        path = out / f"{name}.onnx"
        path.write_bytes(data)
        files.append({"path": path.name, "size": len(data), "sha256": digest(path)})
    lock = {
        "schema_version": 1,
        "name": "bge-m3-heads-local-export",
        "repository": source["repository"],
        "revision": source["revision"],
        "profile": profile["id"],
        "candidate_sha256": digest(PROFILE),
        "source_lock_sha256": digest(SOURCE),
        "format": "local-only",
        "opset": 17,
        "files": files,
    }
    (out / RUNTIME.name).write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    if lock != json.loads(RUNTIME.read_bytes()):
        raise ValueError("Export differs from the proposed lock. Inspect the new directory before review.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    export(args.snapshot, args.out)
