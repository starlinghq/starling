"""The local GPU harness must stop before using old binaries when a prerequisite build fails.

No GPU, model, network access or .NET build is used: the shell runs against command stubs in a temporary checkout.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class BuildFailureTests(unittest.TestCase):
    def test_failed_build_never_reaches_acquisition_tests_or_soaks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tools = root / "tools"
            tools.mkdir()
            script = tools / "cuda-qualification-local.sh"
            shutil.copyfile(ROOT / "tools" / script.name, script)
            commands = root / "commands"
            commands.mkdir()

            def command(name: str, source: str) -> None:
                path = commands / name
                path.write_text(
                    "#!/usr/bin/env bash\nset -eu\n" + source, encoding="utf-8"
                )
                path.chmod(0o755)

            command(
                "git",
                "[[ $1 != rev-parse ]] || echo 0123456789abcdef0123456789abcdef01234567\nexit 0\n",
            )
            command("agent-budget", "echo ok\n")
            command(
                "nvidia-smi",
                'case "$*" in\n'
                '  *--query-gpu=name*) echo "NVIDIA GeForce RTX 3090" ;;\n'
                "  *--query-gpu=driver_version*) echo 580.0 ;;\n"
                "esac\n",
            )
            command(
                "uv",
                "if [[ $1 == venv ]]; then\n"
                "  destination=${!#}\n"
                '  mkdir -p "$destination/bin"\n'
                '  cp "$FAKE_PYTHON" "$destination/bin/python"\n'
                'elif [[ "$*" == *freeze* ]]; then\n'
                '  echo "reference-environment==1"\n'
                "fi\n",
            )
            command("python", 'echo "$FAKE_SITE"\n')
            command(
                "dotnet",
                "if [[ $1 == --list-sdks ]]; then echo 10.0.100; exit 0; fi\n"
                'printf "%s\\n" "$*" >>"$DOTNET_CALLS"\n'
                'echo "intentional compiler failure" >&2\n'
                "exit 1\n",
            )
            site = root / "site"
            (site / "nvidia" / "cuda_runtime" / "lib").mkdir(parents=True)
            (root / "models").mkdir()
            out = root / "out"
            environment = {
                **os.environ,
                "PATH": str(commands) + os.pathsep + os.environ["PATH"],
                "STARLING_MODELS": str(root / "models"),
                "CUDA_QUALIFICATION_WORK": str(root / "work"),
                "FAKE_PYTHON": str(commands / "python"),
                "FAKE_SITE": str(site),
                "DOTNET_CALLS": str(root / "dotnet-calls"),
            }
            result = subprocess.run(
                ["bash", str(script), "--gpu", "0", str(out), "1s"],
                env=environment,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn("intentional compiler failure", result.stderr)
            self.assertEqual((out / "exit-code").read_text().strip(), "1")
            self.assertTrue((out / "DONE").is_file())
            summary = (out / "summary.tsv").read_text()
            self.assertIn("all\tbuild fidelity\tfailed (build-fidelity.log)", summary)
            self.assertNotIn("models-acquired", summary)
            self.assertNotIn("soak", summary)
            self.assertEqual(len((root / "dotnet-calls").read_text().splitlines()), 1)
            self.assertFalse((out / "acquire.log").exists())
            self.assertFalse((out / "tests").exists())
            self.assertFalse((out / "soak").exists())


if __name__ == "__main__":
    unittest.main()
