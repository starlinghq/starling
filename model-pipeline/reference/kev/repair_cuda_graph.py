"""Reproducible graph repair: the builder's `-e cuda -p fp32` Kev-0.8B export made loadable and cache-continuable.

Issue #140, step 1 of the CUDA graph spike's recommendation
(docs/evidence/kev-cuda-graph-spike-2026-11-04/README.md). The spike repaired the export by hand in three steps
(patches/1_failure_a_past_input.py, 2_failure_b_mask.py, 3_failure_b_value_info.py); this script is those three
repairs as one deterministic pass, so the repaired graph can be rebuilt from the pinned builder output and its
digest recorded. It adds 2 initializers and 4 nodes, rewires 2 node inputs, and deletes every intermediate
`value_info` entry; weights are untouched (the graph file references the same external `model.onnx.data`).

The three repairs and their causes (admissions/kev.md "Builder failures on the CUDA fp32 export"):

1. Failure A (model load). The builder's attention-mask reformat subgraph reads the past sequence length from
   `past_key_values.0.key`, assuming layer 0 is an attention layer. In Qwen3.5 layer 0 is a Gated DeltaNet layer, so
   that graph input does not exist. The repair points every such reference at the first attention layer's key/value
   (`past_key_values.3.key` / `.value`), which has the same [B, kv_heads, past, head_dim] layout. Deterministic: the
   first attention layer is found from the graph's own inputs.
2. Failure B, part 1 (continuing from a cached state). The builder's causal triangle is [S, S] (S = new tokens) and
   cannot broadcast to [B, 1, S, past + S]: the mask supports prefill and one-token decode only. The repair rebuilds
   the triangle as [S, past + S] with row i allowing the columns below past + i + 1 (Range(0, S) + 1 + past as the
   row bound, and the triangle's width driven by past + S), adding 2 initializers and 4 nodes before the mask's
   `Less`. Deterministic: node names are the builder's (`/model/attn_mask_reformat/...`).
3. Failure B, part 2. After repair 2, ORT's allocation planner reuses buffers across tensors whose declared symbolic
   dims say they are equal but are not when past > 0 (`repeat_kv`: {1,703,8,256} != {1,693,8,256}). The repair drops
   the graph's 1,480 intermediate `value_info` entries so ORT infers shapes itself. The wrong declared shape was not
   found; this removes the symptom, not its root cause, and the spike README records it as open.

Input: the pinned builder export's `model.onnx` (builder 0.17.1, `-p fp32 -e cuda`,
`--extra_options exclude_lm_head=true exclude_mtp=true`; SHA-256 b87bde0525c53d5ac3e6d9914bce9b5317cd89eefadfd6c3251579ec8660a763,
hosted at Starlinghq/kev-0.8b-onnx). The output keeps `load_external_data=False`, so the weights file must sit next
to the input under its own name; copy or link the input's `model.onnx.data` to the output directory.

Reproduced digests (builder export 2026-10-08 as re-exported 2026-11-04; the repaired graph of both runs is the same):
  p1 65be7716e7cac268ee807fc95f490ec8a5800853ccdcc57faba8be8c29ebc0e9
  p2 3601b7e4b29186afb581d1e16c2a00bc57543a2d85802e6e55963c8245089a16
  p3 a6478f4534ac898558ff8f5b3207af546c52cd6249848ff9d8a4f74eef858ab0   <- the hosted repaired graph

Environment: Python 3.12, onnx 1.23.1 (model-pipeline/reference/kev/requirements-cuda.txt, env env-ortgpu). No GPU
and no onnxruntime needed for the repair itself.

Usage:
    python repair_cuda_graph.py <builder model.onnx> <out model.onnx>          # all three repairs
    python repair_cuda_graph.py <in> <out> --stage p1|p2|p3                    # one stage, for diagnosis
    python repair_cuda_graph.py <in> <out> --check                             # refuse if the digest is unknown
"""

from __future__ import annotations

import argparse
import hashlib
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

# The digests this script must reproduce (the spike's three hand repairs, run 2026-11-04). --stage p1/p2 checks the
# first, the default p3 output the last. The input digest is checked too: the repairs are defined on the pinned
# builder output, not on any export.
KNOWN = {
    "input": "b87bde0525c53d5ac3e6d9914bce9b5317cd89eefadfd6c3251579ec8660a763",
    "p1": "65be7716e7cac268ee807fc95f490ec8a5800853ccdcc57faba8be8c29ebc0e9",
    "p2": "3601b7e4b29186afb581d1e16c2a00bc57543a2d85802e6e55963c8245089a16",
    "p3": "a6478f4534ac898558ff8f5b3207af546c52cd6249848ff9d8a4f74eef858ab0",
}
PAST_SUBGRAPH = "/model/attn_mask_reformat/past_key_subgraph/"
IDS_SUBGRAPH = "/model/attn_mask_reformat/input_ids_subgraph/"


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def repair_past_input(model: onnx.ModelProto) -> list[tuple[str, str, str]]:
    """Repair 1 (failure A): every mask-subgraph reference to layer 0's past key/value goes to the first attention
    layer's, found from the graph's own inputs (the first `past_key_values.N.key`)."""
    inputs = {i.name for i in model.graph.input}
    first_key = next((f"past_key_values.{i}.key" for i in range(64) if f"past_key_values.{i}.key" in inputs), None)
    if first_key is None:
        raise SystemExit("no past_key_values.N.key graph input: not a Qwen3.5-style hybrid builder export")
    first_value = first_key.replace(".key", ".value")
    changed = []
    for node in model.graph.node:
        for k, name in enumerate(node.input):
            if name.startswith("past_key_values.") and name not in inputs:
                suffix = name.rsplit(".", 1)[-1]
                node.input[k] = first_key if suffix == "key" else first_value
                changed.append((node.name, name, node.input[k]))
    if not changed:
        raise SystemExit("repair 1 found nothing to rewire: the graph loads as built (different builder or profile)")
    return changed


def repair_mask(model: onnx.ModelProto) -> None:
    """Repair 2 (failure B, part 1): rebuild the causal triangle as [S, past + S]."""
    nodes = {n.name: n for n in model.graph.node}
    concat2, less = nodes[IDS_SUBGRAPH + "Concat_2"], nodes[IDS_SUBGRAPH + "Less"]
    s_scalar = nodes[IDS_SUBGRAPH + "Gather_2"].output[0]
    past_scalar = nodes[PAST_SUBGRAPH + "Gather"].output[0]
    concat2.input[1] = nodes[IDS_SUBGRAPH + "Unsqueeze_3"].output[0]  # past + S
    model.graph.initializer.extend(
        [
            numpy_helper.from_array(np.array(0, dtype=np.int64), "kev_fix/zero"),
            numpy_helper.from_array(np.array(1, dtype=np.int64), "kev_fix/one"),
            numpy_helper.from_array(np.array([-1, 1], dtype=np.int64), "kev_fix/col_shape"),
        ]
    )
    new = [
        helper.make_node("Range", ["kev_fix/zero", s_scalar, "kev_fix/one"], ["kev_fix/rows"], name="kev_fix/Range"),
        helper.make_node("Add", ["kev_fix/rows", "kev_fix/one"], ["kev_fix/rows1"], name="kev_fix/Add1"),
        helper.make_node("Add", ["kev_fix/rows1", past_scalar], ["kev_fix/rows_past"], name="kev_fix/AddPast"),
        helper.make_node("Reshape", ["kev_fix/rows_past", "kev_fix/col_shape"], ["kev_fix/row_bound"], name="kev_fix/Reshape"),
    ]
    less.input[1] = "kev_fix/row_bound"
    # keep topological order: insert the new nodes just before Less
    idx = list(model.graph.node).index(less)
    for k, node in enumerate(new):
        model.graph.node.insert(idx + k, node)


def repair_value_info(model: onnx.ModelProto) -> int:
    """Repair 3 (failure B, part 2): drop every declared intermediate shape so ORT infers them."""
    count = len(model.graph.value_info)
    del model.graph.value_info[:]
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the repaired fp32 CUDA graph from the pinned builder export (see module docstring).")
    parser.add_argument("src", help="the pinned builder export's model.onnx")
    parser.add_argument("dst", help="output model.onnx (weights stay external: copy model.onnx.data next to it)")
    parser.add_argument("--stage", choices=["p1", "p2", "p3"], default="p3", help="stop after repair 1, 2 or 3")
    parser.add_argument("--check", action="store_true", help="fail unless src and dst match the recorded digests")
    args = parser.parse_args()

    src_digest = sha256_file(args.src)
    if args.check and src_digest != KNOWN["input"]:
        raise SystemExit(f"input {src_digest} is not the pinned builder export {KNOWN['input']}")

    model = onnx.load(args.src, load_external_data=False)
    changed = repair_past_input(model)
    for node, old, new in changed:
        print(f"repair 1: {node}: {old} -> {new}")
    if args.stage == "p1":
        onnx.save(model, args.dst)
    else:
        repair_mask(model)
        print("repair 2: causal triangle rebuilt as [S, past + S]; 4 nodes and 3 initializers added")
        if args.stage == "p2":
            onnx.save(model, args.dst)
        else:
            removed = repair_value_info(model)
            print(f"repair 3: {removed} value_info entries removed")
            onnx.save(model, args.dst)

    dst_digest = sha256_file(args.dst)
    print(f"{args.dst}: sha256 {dst_digest}")
    if args.check:
        expected = KNOWN[args.stage]
        if dst_digest != expected:
            raise SystemExit(f"digest {dst_digest} does not match the recorded {args.stage} {expected}")
        print(f"matches the recorded {args.stage} digest")


if __name__ == "__main__":
    main()
