"""Collect development observations from a local framework checkpoint or ONNX CPU graphs."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .assets import PROFILE, PROPOSAL, RUNTIME, SOURCE, WIDTH, checked, digest, linear_params, locks

CORPUS = PROPOSAL / "cases.jsonl"


def framework(snapshot, files):
    import torch
    import torch.nn.functional as functional
    from transformers import XLMRobertaConfig, XLMRobertaModel

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    config = XLMRobertaConfig.from_dict(json.loads(checked(snapshot, files["config.json"]).read_bytes()))
    config._attn_implementation = "eager"
    state = torch.load(checked(snapshot, files["pytorch_model.bin"]), weights_only=True, mmap=True, map_location="cpu")
    encoder = XLMRobertaModel(config)
    encoder.load_state_dict(state, strict=True, assign=True)
    encoder.eval()
    params = linear_params(snapshot)

    @torch.inference_mode()
    def infer(ids):
        tokens = torch.tensor([ids], dtype=torch.long)
        hidden = encoder(input_ids=tokens, attention_mask=torch.ones_like(tokens)).last_hidden_state
        weights = functional.linear(hidden, *params["sparse"]).relu()[0, :, 0]
        projected = functional.linear(hidden[:, 1:], *params["colbert"])
        vectors = functional.normalize(projected, dim=-1)[0]
        if not torch.isfinite(weights).all() or not torch.isfinite(hidden).all():
            raise ValueError("Non-finite framework output")
        # Reduce independently in vocabulary space before selecting positive entries.
        vocab = torch.zeros(config.vocab_size).scatter_reduce_(0, tokens[0], weights, "amax")
        vocab[[0, 1, 2, 3]] = 0
        sparse = {str(i): vocab[i].item() for i in torch.nonzero(vocab).flatten().tolist()}
        return sparse, vectors.numpy()

    return infer


def onnx_cpu(snapshot, files, graphs):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False

    def session(path):
        return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    checked(snapshot, files["onnx/model.onnx_data"])
    encoder = session(checked(snapshot, files["onnx/model.onnx"]))
    spec = json.loads(RUNTIME.read_bytes())
    if spec["candidate_sha256"] != digest(PROFILE) or spec["source_lock_sha256"] != digest(SOURCE):
        raise ValueError("Graph lock mismatch")
    heads = {item["path"]: session(checked(graphs, item)) for item in spec["files"]}

    def infer(ids):
        tokens = np.array([ids], dtype=np.int64)
        feeds = {"input_ids": tokens, "attention_mask": np.ones_like(tokens)}
        hidden = encoder.run(["token_embeddings"], feeds)[0]
        inputs = {"token_embeddings": hidden}
        weights = heads["sparse.onnx"].run(["sparse_weights"], inputs)[0]
        projected = heads["colbert.onnx"].run(["colbert_projection"], inputs)[0]
        if weights.shape != (1, len(ids), 1) or projected.shape != (1, len(ids), WIDTH):
            raise ValueError("Unexpected head shape")
        if not all(np.isfinite(x).all() for x in (hidden, weights, projected)):
            raise ValueError("Non-finite ONNX output")
        sparse = {}
        for i, w in zip(ids, weights[0, :, 0], strict=True):
            if i > 3 and w > 0:
                sparse[str(i)] = max(sparse.get(str(i), 0.0), float(w))
        rows = projected[0, 1:]
        return sparse, rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)

    return infer


def collect(snapshot, graphs, out):
    from tokenizers import Tokenizer

    profile, _ = locks()
    files = {item["path"]: item for item in profile["origin"]["files"]}
    tok = Tokenizer.from_file(str(checked(snapshot, files["tokenizer.json"])))
    tok.no_padding()
    tok.enable_truncation(max_length=profile["behavior"]["max_tokens"], direction="right", strategy="longest_first")
    infer = framework(snapshot, files) if graphs is None else onnx_cpu(snapshot, files, graphs)
    cases = []
    for line in CORPUS.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        encoded = tok.encode(row["text"])
        sparse, vectors = infer(encoded.ids)
        if vectors.shape != (len(encoded.ids) - 1, WIDTH) or not np.isfinite(vectors).all():
            raise ValueError(f"Invalid token matrix: {row['id']}")
        if not cases:
            query = vectors
        score = (query @ vectors.T).max(axis=1).sum()
        cases.append(
            dict(
                row,
                ids=encoded.ids,
                mask=encoded.attention_mask,
                types=encoded.type_ids,
                count=len(encoded.ids),
                sparse=sparse,
                dimension=WIDTH,
                vectors=vectors.flatten().tolist(),
                maxsim=float(score),
            )
        )
    packages = ["numpy", "tokenizers"] + (["torch", "transformers"] if graphs is None else ["onnxruntime"])
    data = {
        "path": "reference" if graphs is None else "python-onnx",
        "identity": {p.name: digest(p) for p in (PROFILE, SOURCE, RUNTIME, CORPUS)},
        "environment": {
            "python": platform.python_version(),
            "os": platform.system(),
            "arch": platform.machine(),
            "threads": 2,
            "device": "cpu",
            **{key: version(key) for key in packages},
        },
        "cases": cases,
    }
    with out.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--graphs", type=Path, help="Use ONNX instead of PyTorch")
    args = parser.parse_args()
    collect(args.snapshot, args.graphs, args.out)
