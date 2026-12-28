"""Weight-free export and comparison checks for the two opt-in projections."""

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

# These are source-tree reference tools, outside the installed model_pipeline package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from reference.bert.bge_m3.assets import PROFILE, RUNTIME, SOURCE, WIDTH, checked, digest, locks
    from reference.bert.bge_m3.export import graph
finally:
    sys.path.pop(0)


def test_dense_candidate_and_separate_locks():
    profile, source = locks()
    runtime = json.loads(RUNTIME.read_bytes())
    assert runtime["revision"] == source["revision"]
    assert runtime["candidate_sha256"] == digest(PROFILE)
    assert runtime["source_lock_sha256"] == digest(SOURCE)
    assert {row["path"] for row in runtime["files"]} == {"sparse.onnx", "colbert.onnx"}
    assert not any(f["path"].endswith("_linear.pt") for f in profile["origin"]["files"])
    assert profile["behavior"]["pooling"] == "cls"
    assert profile["behavior"]["normalize"] == "l2"


def test_source_digest_mismatch_fails_before_loading(tmp_path):
    entry = locks()[1]["files"][0]
    (tmp_path / entry["path"]).write_bytes(bytes(entry["size"]))
    with pytest.raises(ValueError, match="SHA-256"):
        checked(tmp_path, entry)


@pytest.mark.parametrize(("head", "width"), [("sparse", 1), ("colbert", WIDTH)])
def test_deterministic_projection_with_bias_and_dynamic_dimensions(head, width):
    weight = np.zeros((width, WIDTH), np.float32)
    weight[0, 1] = 2
    bias = np.zeros(width, np.float32)
    bias[0] = -1
    args = head, weight, bias, "a" * 40, "b" * 64
    data = graph(*args)
    assert graph(*args) == data
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
    for batch, sequence in [(1, 2), (3, 5)]:
        hidden = np.zeros((batch, sequence, WIDTH), np.float32)
        hidden[:, -1, 1] = 3
        actual = session.run(None, {"token_embeddings": hidden})[0]
        expected = np.zeros((batch, sequence, width), np.float32)
        expected[:, :-1, 0] = 0 if head == "sparse" else -1
        expected[:, -1, 0] = 5
        np.testing.assert_array_equal(actual, expected)
    weight[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        graph(*args)
