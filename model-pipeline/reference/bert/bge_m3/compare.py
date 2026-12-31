"""Check discrete contracts and measure drift. No gate or numerical acceptance policy."""

import argparse
import json
from pathlib import Path

import numpy as np

from .assets import PROFILE, RUNTIME, SOURCE, WIDTH, digest
from .run import CORPUS

PATHS = ("reference", "python-onnx", "dotnet-ids", "dotnet-text")


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return dict(pairs)


def validate(row):
    ids = row["ids"]
    count = len(ids)
    if (
        not 2 <= count <= 8192
        or ids[0] != 0
        or ids[-1] != 2
        or any(type(i) is not int or not 0 <= i < 250002 for i in ids)
        or row["mask"] != [1] * count
        or row["types"] != [0] * count
        or row["count"] != count
        or row["dimension"] != WIDTH
        or len(row["vectors"]) != (count - 1) * WIDTH
    ):
        raise ValueError(f"Invalid token layout: {row['id']}")
    if not set(row["sparse"]) <= {str(i) for i in ids if i > 3}:
        raise ValueError(f"Invalid sparse id: {row['id']}")
    values = {
        "sparse": [row["sparse"][k] for k in sorted(row["sparse"])],
        "vectors": row["vectors"],
        "maxsim": [row["maxsim"]],
    }
    result = {}
    for key, data in values.items():
        array = np.asarray(data)
        if array.ndim != 1 or array.dtype.kind not in "iuf":
            raise ValueError(f"Malformed {key}: {row['id']}")
        array = array.astype(np.float32)
        if not np.isfinite(array).all() or (key == "sparse" and np.any(array <= 0)):
            raise ValueError(f"Invalid {key}: {row['id']}")
        result[key] = array.astype(np.float64)
    return result


def compare(expected, actual):
    errors = {"vectors": [], "sparse": [], "maxsim": []}
    for ref, obs in zip(expected, actual, strict=True):
        a, b = validate(ref), validate(obs)
        for field in ("id", "text", "ids", "mask", "types", "count", "dimension"):
            if ref[field] != obs[field]:
                raise ValueError(f"{ref['id']}: {field} mismatch")
        if ref["sparse"].keys() != obs["sparse"].keys():
            raise ValueError(f"{ref['id']}: sparse keys differ")
        for key in errors:
            errors[key].append(np.abs(a[key] - b[key]))

    stats = {}
    for key, chunks in errors.items():
        delta = np.concatenate(chunks)
        stats[key] = {
            "elements": int(delta.size),
            "max_abs": float(delta.max()) if delta.size else None,
            "mean_abs": float(delta.mean()) if delta.size else None,
            "p95_abs": float(np.percentile(delta, 95)) if delta.size else None,
        }
    return stats


def report(directory):
    corpus = [json.loads(line) for line in CORPUS.read_text(encoding="utf-8").splitlines()]
    if len(corpus) < 2 or len({r["id"] for r in corpus}) != len(corpus):
        raise ValueError("Empty, insufficient or duplicate cases")
    identity = {p.name: digest(p) for p in (PROFILE, SOURCE, RUNTIME, CORPUS)}
    captures = {}
    hashes = {}
    for name in PATHS:
        path = directory / f"{name}.json"
        data = json.loads(path.read_bytes(), object_pairs_hook=unique)
        hashes[name] = digest(path)
        if data["path"] != name or data["identity"] != identity:
            raise ValueError(f"{name}: wrong asset identity or capture path")
        if name.startswith("dotnet") and data["reference_sha256"] != hashes["reference"]:
            raise ValueError(f"{name}: stale reference")
        if [{"id": r["id"], "text": r["text"]} for r in data["cases"]] != corpus:
            raise ValueError(f"{name}: corpus mismatch")
        captures[name] = data
    return {
        "status": "development-only",
        "numeric_policy": "unset",
        "gates": "not-run",
        "identity": identity,
        "capture_sha256": hashes,
        "environments": {name: data["environment"] for name, data in captures.items()},
        "cases": len(corpus),
        "comparisons": {
            f"{base} vs {name}": compare(captures[base]["cases"], captures[name]["cases"])
            for base, names in [("reference", PATHS[1:]), ("python-onnx", PATHS[2:])]
            for name in names
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.directory), indent=2, allow_nan=False))
