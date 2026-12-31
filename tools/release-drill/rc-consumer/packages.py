"""Select the reviewed 0.6.0 CPU train from the full drill, or verify a downloaded artifact."""

import hashlib
import re
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
VERSION = "0.6.0"
# In publication order. No fallback to publishing the rest of the directory.
BASE = (
    "Starlings.Acquisition",
    "Starlings.Runtime.Onnx",
    "Starlings.Models.Abstractions",
)
TOKEN = "Starlings.Tokenizers"
PACKAGES = {
    BASE[0]: (),
    BASE[1]: ("Microsoft.ML.OnnxRuntime.Managed",),
    BASE[2]: (BASE[0],),
    "Starlings.Models.PaddleOcr": BASE,
    "Starlings.Models.E5": (*BASE, TOKEN),
    "Starlings.Models.Gliner2": (*BASE, TOKEN),
}
PINS = {TOKEN: "[0.3.6]", "Microsoft.ML.OnnxRuntime.Managed": "[1.30.0]"}


def require(ok, detail):
    if not ok:
        sys.exit(detail)


def verify(folder, commit, *, selected=True):
    record = (ROOT / "docs/releases/ai-0.6.0.md").read_text()
    listed = re.findall(r"^\| `(Starlings\.[\w.]+)` \| 0\.6\.0 \|", record, re.M)
    require(sorted(listed) == sorted(PACKAGES), "Unexpected 0.6.0 release record")
    require(re.fullmatch("[0-9a-f]{40}", commit), "Expected full Git commit")
    names = {
        f"{pkg}.{VERSION}.{ext}" for pkg in PACKAGES for ext in ("nupkg", "snupkg")
    }
    if selected:
        actual = {p.name for p in folder.iterdir()}
        require(
            actual == names,
            f"Incorrect artifact: missing {names - actual}, extra {actual - names}",
        )
    hashes = []
    for name in sorted(names):
        path = folder / name
        require(
            path.is_file() and not path.is_symlink(),
            f"Missing or linked archive: {name}",
        )
        pkg = name.rsplit("." + VERSION + ".", 1)[0]
        with zipfile.ZipFile(path) as z:
            spec = pkg + ".nuspec"
            require(
                [n for n in z.namelist() if n.endswith(".nuspec")] == [spec],
                f"Wrong nuspec: {name}",
            )
            meta = ET.fromstring(z.read(spec)).find("{*}metadata")
            require(
                meta.findtext("{*}id") == pkg
                and meta.findtext("{*}version") == VERSION
                and meta.find("{*}repository").get("commit") == commit,
                f"Wrong identity or commit: {name}",
            )
            deps = sorted(
                (d.get("id"), d.get("version"))
                for d in meta.iterfind(".//{*}dependency")
            )
            wanted = sorted((d, PINS.get(d, f"[{VERSION}]")) for d in PACKAGES[pkg])
            require(deps == wanted, f"Unexpected dependencies: {name} {deps}")
            description = meta.findtext("{*}description")
            require(
                description.startswith("0.6.0 Linux x64 CPU only.")
                and not re.search("cuda|gpu", description, re.I),
                f"Wrong scope: {name}",
            )
            if name.endswith(".nupkg"):
                require(
                    z.read("README.md")
                    == (ROOT / "ai-dotnet/src/Release060/README.md").read_bytes(),
                    f"Wrong scope README: {name}",
                )
        hashes.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}\n")
    return "".join(hashes)


if __name__ == "__main__":
    mode, version, commit, directory, *targets = sys.argv[1:]
    require(
        version == VERSION, "Review the next release scope before selecting packages"
    )
    source = Path(directory)
    if mode == "select":
        require(len(targets) == 1, "Expected one new destination")
        dest = Path(targets[0])
        manifest = verify(source, commit, selected=False)
        dest.mkdir()
        for pkg in PACKAGES:
            for ext in ("nupkg", "snupkg"):
                shutil.copyfile(
                    source / f"{pkg}.{VERSION}.{ext}", dest / f"{pkg}.{VERSION}.{ext}"
                )
        require(verify(dest, commit) == manifest, "Artifact changed during selection")
        print(manifest, end="")
    else:
        require(mode == "verify" and not targets, "Expected verify")
        print(verify(source, commit), end="")
