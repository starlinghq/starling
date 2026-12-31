#!/usr/bin/env bash
# Usage: qualify-eg2-video.sh cpu|cuda BUNDLE NEW_RESULTS_DIR
# Source eg2-test-inputs.sh's env first. This script never acquires private files.
set -euo pipefail
[[ $# == 3 && ( $1 == cpu || $1 == cuda ) ]] || exit 2
provider=$1
bundle=$(realpath "$2")
mkdir -- "$3"
out=$(realpath "$3")
cd "$(dirname "$0")/../.."
trap 'echo "$?" > "$out/exit-code"' EXIT
{
    echo "provider=$provider bundle=$bundle"
    git rev-parse HEAD
    git status --short
    uname -sm
    grep -E 'revision:|Microsoft.ML.OnnxRuntime"' model-pipeline/registry/embeddinggemma-2/video-fp32-$provider/manifest.yaml ai-dotnet/Directory.Packages.props
    grep -E '^(repo|revision|manifest_sha256)=' tools/ci/fetch-eg2-video-fixtures.sh
    dotnet --info
} >"$out/environment.log"
tools/ci/fetch-eg2-video-fixtures.sh "$bundle" --verify-only >"$out/verify.log" 2>&1
export STARLING_EMBEDDINGGEMMA2_VIDEO_FIXTURES="$bundle"
: "${STARLING_MODELS:?}" "${STARLING_FFMPEG_DIR:?}" "${STARLING_FFMPEG9_DIR:?}"
for lib in "$STARLING_FFMPEG_DIR" "$STARLING_FFMPEG9_DIR"; do
    echo "$lib" >>"$out/environment.log"
    sha256sum "$lib"/libavcodec.so* >>"$out/environment.log"
    LD_LIBRARY_PATH="$lib" "$lib/../bin/ffmpeg" -version >>"$out/environment.log"
done
unset STARLING_CUDA_TESTS
failed=0
run() {
    local name=$1 project=$2 status=0
    shift 2
    mkdir "$out/$name"
    dotnet test --project "ai-dotnet/tests/Starlings.Models.EmbeddingGemma2.$project" -c Release \
        -p:RestoreLockedMode=true --results-directory "$out/$name" -- --report-xunit-trx "$@" \
        >"$out/$name/run.log" 2>&1 || status=$?
    echo "$name exit=$status reports=$out/$name" | tee -a "$out/results.log"
    if ((status)); then failed=1; fi
    python3 - "$out/$name" >>"$out/results.log" <<'PY' || failed=1
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
results = [r for trx in Path(sys.argv[1]).rglob("*.trx")
           for r in ET.parse(trx).iterfind(".//{*}UnitTestResult")]
for r in results:
    print(r.get("outcome"), r.get("testName"))
sys.exit(int(not results or any(r.get("outcome") != "Passed" for r in results)))
PY
}
run decoder8 Video.FFmpeg.Tests
run decoder9 Video.FFmpeg9.Tests
if [[ $provider == cuda ]]; then
    nvidia-smi >>"$out/environment.log"
    export STARLING_CUDA_TESTS=1
    run parity Tests.Cuda --filter-class '*CudaVideoParityTests'
else
    run video Tests --filter-class 'Starlings.Models.EmbeddingGemma2.Tests.Video*'
fi
exit "$failed"
