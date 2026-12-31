"""Exercise the documented Bash sequence without network, weights or a .NET runtime."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]


class VideoFixtureDocsTests(unittest.TestCase):
    def test_failed_acquisition_or_verification_never_runs_tests(self):
        section = (TOOLS / "README.md").read_text(encoding="utf-8").split(
            "### EmbeddingGemma 2 video fixture bundles", 1
        )[1]
        commands = section.split("```", 2)[1].split("\n", 1)[1]
        for failure in ("fetch", "checksum"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                ci = root / "tools" / "ci"
                ci.mkdir(parents=True)
                shutil.copy(TOOLS / "ci" / "fetch-eg2-video-fixtures.sh", ci)
                stale = root / "previous"
                stale.mkdir()
                trace = root / "trace"

                def stub(path, body):
                    path.write_text("#!/bin/bash\n" + body + "\n", encoding="utf-8")
                    path.chmod(0o755)

                stub(root / "hf", 'echo fetch >> "$TRACE"\n'
                     'if [[ $FAILURE == fetch ]]; then exit 17; fi\n'
                     'echo invalid > SHA256SUMS')
                stub(ci / "eg2-test-inputs.sh", 'echo prepare >> "$TRACE"')
                stub(root / "dotnet", 'echo "$*" >> "$TRACE"')
                (stale / "env").touch()
                result = subprocess.run(
                    ["bash", "--noprofile", "--norc", "-c", commands],
                    cwd=root,
                    env={
                        "PATH": f"{root}:{os.defpath}",
                        "TMPDIR": tmp,
                        "TRACE": str(trace),
                        "TEST_INPUTS": str(stale),
                        "STARLING_EMBEDDINGGEMMA2_VIDEO_FIXTURES": str(stale),
                        "FAILURE": failure,
                    },
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(trace.read_text().splitlines(), ["fetch"], result.stderr)
                self.assertEqual(result.returncode, 17 if failure == "fetch" else 1, result.stderr)
                if failure == "checksum":
                    self.assertIn("SHA256SUMS: FAILED", result.stdout)
