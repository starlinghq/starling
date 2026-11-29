"""A superseded Commons upload must use the pinned archive revision."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "reference" / "embeddinggemma2" / "fetch_eg2_release_media.py"
SPEC = importlib.util.spec_from_file_location("fetch_eg2_release_media", SCRIPT)
media = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(media)


@pytest.mark.parametrize("archive_changes", [{}, {"sha1": "f" * 40}, {"timestamp": "2026-06-01T00:00:00Z"}])
def test_superseded_media_uses_only_the_exact_archive(monkeypatch, tmp_path, archive_changes):
    title = "File:Fixture.jpg"
    revision = "2026-06-29T23:07:11Z"
    content = b"pinned image bytes"
    digest = hashlib.sha1(content).hexdigest()
    original = "https://upload.wikimedia.org/wikipedia/commons/0/01/Fixture.jpg"
    archived = "https://upload.wikimedia.org/wikipedia/commons/archive/0/01/20261101%21Fixture.jpg"
    record = {
        "title": title,
        "url": original,
        "description_url": "https://commons.wikimedia.org/wiki/File:Fixture.jpg",
        "revision_timestamp": revision,
        "sha1": digest,
        "bytes": len(content),
        "mime": "image/jpeg",
    }
    source = tmp_path / "media.json"
    source.write_text(json.dumps({"images": {"selected": [record]}}))
    out = tmp_path / "out"
    requests = []
    downloads = []

    def get(params):
        if params["prop"] == "templates":
            return {"query": {"pages": []}}
        requests.append(params)
        info = {
            "timestamp": "2026-11-01T00:00:00Z",
            "sha1": "a" * 40,
            "size": 12,
            "url": original,
            "extmetadata": {"License": {"value": "pd"}},
        }
        if "iistart" in params:
            info.update(timestamp=revision, sha1=digest, size=len(content), url=archived)
            info.update(archive_changes)
        return {"query": {"pages": [{"title": title, "imageinfo": [info]}]}}

    def download(url):
        downloads.append(url)
        return content

    monkeypatch.setattr(media, "_get", get)
    monkeypatch.setattr(media, "_download", download)
    monkeypatch.setattr(media, "image_properties", lambda _: {})
    monkeypatch.setattr(media.time, "sleep", lambda _: None)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--media", str(source), "--out", str(out)])

    assert media.main() == 0
    assert len(requests) == 2
    assert requests[1]["iistart"] == revision
    assert requests[1]["iilimit"] == "1"
    images = json.loads((out / "images.json").read_text())["images"]
    archive_file = out / "commons-image-00.jpg"
    if archive_changes:
        assert downloads == []
        assert images == []
        assert not archive_file.exists()
        assert "recorded revision" in json.loads((out / "licenses.json").read_text())["rejected"][0]["reason"]
    else:
        assert downloads == [archived]
        assert images[0]["url"] == archived
        assert archive_file.read_bytes() == content
