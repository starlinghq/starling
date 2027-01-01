"""Check the local candidate set, then the resolved consumer graph."""

import base64
import hashlib
import json
import sys
from pathlib import Path

from packages import PACKAGES, require, verify
from packages import ROOT as root

feed, commit, phase = sys.argv[1:]
expected = set(PACKAGES)
if phase == "feed":
    invoice = root / "model-pipeline/reference/corpus"
    case = next(
        c
        for c in map(
            json.loads, (invoice / "ocr-corpus-v1.jsonl").read_text().splitlines()
        )
        if c["id"] == "invoice"
    )
    pixels = (invoice / case["image"]).read_bytes()
    require(
        hashlib.sha256(pixels).hexdigest() == case["sha256"], "Invoice SHA mismatch"
    )
    Path("invoice.png").write_bytes(pixels)
    Path("expected.txt").write_text("\n".join(case["lines"]))
    if feed == "public":
        sys.exit(0)
    print(verify(Path(feed), commit), end="")
else:
    deps = json.loads(Path("packages.lock.json").read_text())["dependencies"]["net10.0"]
    require(expected <= deps.keys(), f"Missing packages: {expected - deps.keys()}")
    pin = json.loads(
        (root / "ai-dotnet/src/Starlings.Models.E5/packages.lock.json").read_text()
    )
    token = deps["Starlings.Tokenizers"]
    require(
        token["type"] == "Transitive"
        and token["resolved"] == "0.3.6"
        and token["contentHash"]
        == pin["dependencies"]["net10.0"]["Starlings.Tokenizers"]["contentHash"],
        "Incorrect transitive Tokenizers version or digest",
    )
    ai = "Microsoft.Extensions.AI.Abstractions"
    ai_pin = json.loads(
        (
            root / "ai-dotnet/src/Starlings.Generation.Abstractions/packages.lock.json"
        ).read_text()
    )["dependencies"]["net10.0"][ai]
    require(
        deps[ai]["type"] == "Transitive"
        and deps[ai]["resolved"] == ai_pin["resolved"]
        and deps[ai]["contentHash"] == ai_pin["contentHash"],
        "Unexpected AI abstractions version or digest",
    )
    for name, dep in deps.items():
        if name in expected:
            require(dep["resolved"] == "0.6.0", f"Wrong version: {name}")
            if feed != "public":
                raw = (Path(feed) / f"{name}.0.6.0.nupkg").read_bytes()
                require(
                    base64.b64encode(hashlib.sha512(raw).digest()).decode()
                    == dep["contentHash"],
                    f"Wrong package digest: {name}",
                )
        elif name.startswith("Starlings.") and name != "Starlings.Tokenizers":
            sys.exit(f"Unexpected package: {name}")
        if name.startswith("Starlings."):
            print(name, dep["type"], dep["resolved"])
