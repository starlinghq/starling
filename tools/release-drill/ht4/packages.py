"""Pack and verify the four experimental HT4 archives and matching symbols."""

import hashlib
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
VERSION = "0.7.0-preview.3"
BASE = ("Starlings.Weights", "Starlings.Quantization")
PACKAGES = (*BASE, "Starlings.Runtime.Rocm", "Starlings.Runtime.Cuda")


def require(ok, detail):
    if not ok:
        sys.exit(detail)


def verify(folder, commit):
    notes = (ROOT / f"docs/releases/ai-{VERSION}.md").read_text()
    require(re.fullmatch("[0-9a-f]{40}", commit), "Expected a full Git commit")
    require(
        re.findall(r"^\| `(Starlings\.[\w.]+)` \|", notes, re.MULTILINE)
        == list(PACKAGES),
        "Unexpected HT4 release record",
    )
    names = {f"{p}.{VERSION}.{ext}" for p in PACKAGES for ext in ("nupkg", "snupkg")}
    require({p.name for p in folder.iterdir()} == names, "Unexpected HT4 archives")
    for name in sorted(names):
        path = folder / name
        require(path.is_file() and not path.is_symlink(), f"Invalid archive {name}")
        pkg = name.split("." + VERSION + ".")[0]
        with zipfile.ZipFile(path) as archive:
            spec = pkg + ".nuspec"
            meta = ET.fromstring(archive.read(spec)).find("{*}metadata")
            require(
                meta.findtext("{*}id") == pkg
                and meta.findtext("{*}version") == VERSION
                and (
                    name.endswith(".snupkg")
                    or meta.findtext("{*}license") == "MIT OR Apache-2.0"
                )
                and meta.findtext("{*}description").startswith("Experimental.")
                and meta.find("{*}repository").get("commit") == commit,
                f"Wrong identity, scope or commit in {name}",
            )
            deps = sorted(
                (d.get("id"), d.get("version"))
                for d in meta.iterfind(".//{*}dependency")
            )
            expected = [] if pkg in BASE else sorted((p, f"[{VERSION}]") for p in BASE)
            require(deps == expected, f"Unexpected dependencies in {name}")
            contents = {"_rels/.rels", "[Content_Types].xml", spec}
            lib = f"lib/net10.0/{pkg}"
            if name.endswith(".snupkg"):
                contents.add(lib + ".pdb")
            else:
                contents.update(
                    {lib + ".dll", lib + ".xml", "README.md", "THIRD-PARTY-NOTICES.md"}
                )
                src = ROOT / "ai-dotnet/src"
                require(
                    archive.read("README.md") == (src / pkg / "README.md").read_bytes()
                    and archive.read("THIRD-PARTY-NOTICES.md")
                    == (src / "Shared/Ht4/NOTICE.md").read_bytes(),
                    f"Wrong documentation in {name}",
                )
            items = archive.namelist()
            rest = set(items) - contents
            require(
                len(items) == len(contents) + 1
                and contents.issubset(items)
                and len(rest) == 1
                and re.fullmatch(
                    "package/services/metadata/core-properties/[0-9a-f]{32}\\.psmdcp",
                    rest.pop(),
                ),
                f"Unexpected content in {name}",
            )
        print(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}")


def drill(folder):
    folder.mkdir()
    for pkg in PACKAGES:
        subprocess.run(
            ["dotnet", "pack", "ai-dotnet/src/" + pkg, "-c", "Release", "-o", folder],
            check=True,
        )
    # No inherited build properties, machine feed or pre-existing package cache.
    with tempfile.TemporaryDirectory() as tmp:
        app = Path(tmp)
        for runtime in PACKAGES[2:]:
            device = runtime.split(".")[-1]
            p = app / device
            p.mkdir()
            (p / "Check.csproj").write_text(f"""<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup><TargetFramework>net10.0</TargetFramework><OutputType>Exe</OutputType></PropertyGroup>
  <ItemGroup><PackageReference Include="{runtime}" Version="[{VERSION}]" /></ItemGroup>
</Project>""")
            (p / "Program.cs").write_text(f"""using Starlings.Quantization;
using Starlings.Weights;
using {runtime};
System.Console.WriteLine(typeof(HgnFile).AssemblyQualifiedName);
System.Console.WriteLine(typeof(Qwen4Session).AssemblyQualifiedName);
System.Console.WriteLine(typeof(DenseSession).AssemblyQualifiedName);
System.Console.WriteLine(typeof(DenseBundle).AssemblyQualifiedName);
Gemma4Unified.Profile(true, [1, 106]).Validate();
System.Console.WriteLine(GemmaMedia.Audio(new float[641]).Count);
System.Console.WriteLine(Ht4Encoder.Encode(new float[128 * 128], 128, 128).Packed.Length);
Ht4.Decode(new byte[128], new float[256]);
""")
            subprocess.run(
                [
                    "dotnet",
                    "restore",
                    "--source",
                    folder.resolve(),
                    "--packages",
                    p / "cache",
                ],
                cwd=p,
                check=True,
            )
            subprocess.run(
                ["dotnet", "run", "--no-restore", "-c", "Release"], cwd=p, check=True
            )


if __name__ == "__main__":
    mode, version, commit, directory = sys.argv[1:]
    require(version == VERSION, "Unreviewed HT4 version")
    path = Path(directory)
    if mode == "pack":
        drill(path)
    else:
        require(mode == "verify", "Expected pack or verify")
    verify(path, commit)
