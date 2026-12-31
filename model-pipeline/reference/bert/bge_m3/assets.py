"""Read only local, digest-locked assets. No model repository imports or discovery."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROFILE = ROOT / "candidates/bge-m3/profile.json"
PROPOSAL = ROOT / "proposed/bge-m3/heads"
SOURCE = PROPOSAL / "source.lock.json"
RUNTIME = PROPOSAL / "graphs.lock.json"
WIDTH = 1024
HEADS = {"sparse": 1, "colbert": WIDTH}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(directory, entry):
    path = directory / entry["path"]
    if path.stat().st_size != entry["size"] or digest(path) != entry["sha256"]:
        raise ValueError(f"Asset size or SHA-256 mismatch: {path}")
    return path


def locks():
    profile = json.loads(PROFILE.read_bytes())
    source = json.loads(SOURCE.read_bytes())
    origin = profile["origin"]
    if (
        (source["repository"], source["revision"]) != (origin["repo"], origin["revision"])
        or [f["path"] for f in source["files"]] != [f"{head}_linear.pt" for head in HEADS]
        or profile["behavior"]["hidden_size"] != WIDTH
        or profile["behavior"]["output_name"] != "token_embeddings"
    ):
        raise ValueError("Head source lock disagrees with the BGE-M3 candidate")
    return profile, source


def linear_params(snapshot):
    import torch

    _, source = locks()
    params = {}
    for (name, size), entry in zip(HEADS.items(), source["files"], strict=True):
        path = checked(snapshot, entry)
        state = torch.load(path, map_location="cpu", weights_only=True)
        if set(state) != {"weight", "bias"}:
            raise ValueError(f"Unexpected keys: {name}")
        for key, shape in (("weight", (size, WIDTH)), ("bias", (size,))):
            t = state[key]
            if t.dtype != torch.float16 or t.shape != shape or not torch.isfinite(t).all():
                raise ValueError(f"Invalid {name} {key}")
        params[name] = (state["weight"].float(), state["bias"].float())
    return params
