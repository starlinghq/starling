"""Assemble the files the .NET video tests consume from a generated fixture set."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


def package(bundle: Path, producer_tensors: Path) -> None:
    reference = bundle / "reference"
    tensors = bundle / "tensors"
    if tensors.exists():
        raise FileExistsError(f"Bundle already contains {tensors}")
    with TemporaryDirectory(dir=bundle) as work:
        staged = Path(work)
        archives = staged / "tensors"
        archives.mkdir()
        shutil.copyfile(bundle / "videos" / "videos.json", staged / "videos.json")
        shutil.copyfile(producer_tensors / "tensors.json", staged / "tensors.json")
        for line in (reference / "video-embeddings.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if not row["videos"]:
                continue
            row_id = row["id"]
            if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", row_id):
                raise ValueError(f"Invalid reference row id: {row_id!r}")
            arrays = ["token_embeddings", *(f"video{k}_soft_tokens" for k in range(len(row["videos"])))]
            with (
                ZipFile(producer_tensors / f"{row_id}.npz") as source,
                ZipFile(archives / f"{row_id}.npz", "x", compression=ZIP_DEFLATED, compresslevel=3) as output,
            ):
                for name in arrays:
                    member = f"{name}.npy"
                    output.writestr(member, source.read(member))
        (staged / "videos.json").replace(reference / "videos.json")
        (staged / "tensors.json").replace(reference / "tensors.json")
        archives.rename(tensors)


def checksums(bundle: Path) -> None:
    files = sorted(p for p in bundle.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    with TemporaryDirectory(dir=bundle) as work:
        staged = Path(work) / "SHA256SUMS"
        with staged.open("w", encoding="utf-8") as manifest:
            for path in files:
                with path.open("rb") as data:
                    digest = hashlib.file_digest(data, "sha256").hexdigest()
                print(f"{digest}  {path.relative_to(bundle).as_posix()}", file=manifest)
        staged.replace(bundle / "SHA256SUMS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--producer-tensors", type=Path, required=True)
    args = parser.parse_args()
    package(args.bundle, args.producer_tensors)
    checksums(args.bundle)


if __name__ == "__main__":
    main()
