"""Read-only LFM3 discovery. Run with PYTHONPATH=model-pipeline/src."""
import argparse
import hashlib
import json
from pathlib import Path

import yaml

from model_pipeline import upstream

manifest = Path("model-pipeline/registry/lfm3-1.7b/onnx-fp32-cpu/manifest.yaml")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--scheduled", action="store_true", help="Replay run 52305184665 instead of Hub main")
parser.add_argument("--responses", type=Path, help="Use recorded Hub listings, offline")
args = parser.parse_args()
scheduled = {
    "LiquidAI/LFM3-1.7B": "f72dfe953f534820b0cbbbff63b003fd2d43ced5",
    "LiquidAI/LFM3-1.7B-ONNX": "44ce599cf0f10ae75fd573cacc3cf716cad080c4",
}
fetch = upstream.default_fetcher(args.responses)
snapshot = manifest.read_bytes()
data = yaml.safe_load(snapshot)


def listing(repo, revision):
    target = revision or (scheduled[repo] if args.scheduled else None)
    info = fetch(repo, target)
    files = info.get("siblings") if isinstance(info, dict) else None
    if not isinstance(files, list) or not files or (target and info.get("sha") != target) or any(
        not isinstance(f, dict) or not f.get("blobId") or not f.get("rfilename") for f in files
    ):
        raise upstream.UpstreamError(f"{repo}: missing or inconsistent listing")
    return info


checks = upstream.check_manifest(data, listing)
incomplete = any(c.status == "error" or c.status == "unchecked" or "unavailable" in c.detail for c in checks)
print(json.dumps({
    "source": "52305184665" if args.scheduled else "main",
    "manifest": str(manifest),
    "manifest_sha256": hashlib.sha256(snapshot).hexdigest(),
    "verified": data["maintenance"]["latest_verified_upstream_revision"],
    "discovery_complete": not incomplete,
    "sources": [c.as_dict() for c in checks],
    "comparison": {
        gate: {"baseline": data["qualification"]["gates"][gate]["status"], "observed": "not-run"}
        for gate in sorted({g for c in checks for g in c.gates})
    },
    "decision": "retain pins; discovery supplies no gate evidence",
}, indent=2))
raise SystemExit(2 if incomplete else int(any(c.new_since_known for c in checks)))
