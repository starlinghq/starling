"""Check the local candidate set, then the resolved consumer graph."""
import base64
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[3]
feed, commit, phase = sys.argv[1:]
record = (root / "docs/releases/ai-0.6.0.md").read_text()
expected = set(re.findall(r"^\| `(Starlings\.[\w.]+)` \| 0\.6\.0 \|", record, re.M))


def require(ok, detail):
    if not ok:
        sys.exit(detail)


require(len(expected) == 28 and "Starlings.Models.PaddleOcr" in expected, "Unexpected release record")
if phase == "feed":
    invoice = root / "model-pipeline/reference/corpus"
    case = next(c for c in map(json.loads, (invoice / "ocr-corpus-v1.jsonl").read_text().splitlines())
                if c["id"] == "invoice")
    pixels = (invoice / case["image"]).read_bytes()
    require(hashlib.sha256(pixels).hexdigest() == case["sha256"], "Invoice SHA mismatch")
    Path("invoice.png").write_bytes(pixels)
    Path("expected.txt").write_text("\n".join(case["lines"]))
    if feed == "public":
        sys.exit(0)
    files = {p.name for p in Path(feed).glob("*.nupkg")}
    wanted = {f"{name}.0.6.0.nupkg" for name in expected}
    require(files == wanted, f"Incorrect candidate feed: missing {wanted-files}, extra {files-wanted}")
    for name in sorted(expected):
        package = Path(feed) / f"{name}.0.6.0.nupkg"
        with zipfile.ZipFile(package) as z:
            meta = ET.fromstring(z.read(name + ".nuspec")).find("{*}metadata")
        require(meta.findtext("{*}id") == name and meta.findtext("{*}version") == "0.6.0" and
                meta.find("{*}repository").get("commit") == commit, f"Wrong identity or commit: {package}")
        for dep in meta.iterfind(".//{*}dependency"):
            if dep.get("id") == "Starlings.Tokenizers":
                require(dep.get("version") == "[0.3.6]", f"Incorrect tokenizer pin: {package}")
        print(hashlib.sha256(package.read_bytes()).hexdigest(), package.name)
else:
    deps = json.loads(Path("packages.lock.json").read_text())["dependencies"]["net10.0"]
    pin = json.loads((root / "ai-dotnet/src/Starlings.Models.E5/packages.lock.json").read_text())
    token = deps["Starlings.Tokenizers"]
    require(token["type"] == "Transitive" and token["resolved"] == "0.3.6" and
            token["contentHash"] == pin["dependencies"]["net10.0"]["Starlings.Tokenizers"]["contentHash"],
            "Incorrect transitive Tokenizers version or digest")
    for name, dep in deps.items():
        if name in expected:
            require(dep["resolved"] == "0.6.0", f"Wrong version: {name}")
            if feed != "public":
                raw = (Path(feed) / f"{name}.0.6.0.nupkg").read_bytes()
                require(base64.b64encode(hashlib.sha512(raw).digest()).decode() == dep["contentHash"],
                        f"Wrong package digest: {name}")
        elif name.startswith("Starlings.") and name != "Starlings.Tokenizers":
            sys.exit(f"Unexpected package: {name}")
        if name.startswith("Starlings."):
            print(name, dep["type"], dep["resolved"])
