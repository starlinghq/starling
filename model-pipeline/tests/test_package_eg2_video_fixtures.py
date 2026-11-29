"""Pack the reference arrays without changing their bytes."""

import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

SCRIPT = Path(__file__).resolve().parents[1] / "reference/embeddinggemma2/package_eg2_video_fixtures.py"


def test_packages_decimal_clip_id_and_keeps_only_test_arrays(tmp_path):
    bundle = tmp_path / "bundle"
    raw = tmp_path / "producer-tensors"
    raw.mkdir()
    (bundle / "videos").mkdir(parents=True)
    (bundle / "reference").mkdir()
    (bundle / "videos/videos.json").write_text('{"videos": []}')
    row_id = "h264-short-320x240-24fps-0.5s"
    (bundle / "reference/video-embeddings.jsonl").write_text(json.dumps({"id": row_id, "videos": [{}]}) + "\n")
    (raw / "tensors.json").write_text("{}")
    command = [sys.executable, str(SCRIPT), "--bundle", str(bundle), "--producer-tensors", str(raw)]
    assert subprocess.run(command, capture_output=True, check=False).returncode != 0
    assert not (bundle / "tensors").exists()
    assert not (bundle / "SHA256SUMS").exists()
    with ZipFile(raw / f"{row_id}.npz", "w") as source:
        source.writestr("token_embeddings.npy", b"token embeddings")
        source.writestr("video0_soft_tokens.npy", b"soft tokens")
        source.writestr("video0_frames.npy", b"unused")

    subprocess.run(command, check=True)

    with ZipFile(bundle / "tensors" / f"{row_id}.npz") as packaged:
        assert packaged.namelist() == ["token_embeddings.npy", "video0_soft_tokens.npy"]
        assert packaged.read("token_embeddings.npy") == b"token embeddings"
        assert packaged.read("video0_soft_tokens.npy") == b"soft tokens"
    assert f"tensors/{row_id}.npz" in (bundle / "SHA256SUMS").read_text()
