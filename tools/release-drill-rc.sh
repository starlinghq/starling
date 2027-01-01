#!/usr/bin/env bash
# After packages.py select: release-drill-rc.sh FEED PACKED_SHA NEW_DIR
# After publication: release-drill-rc.sh public TAGGED_SHA NEW_DIR
set -euo pipefail
[[ $# == 3 ]] || exit 2
root=$(cd "$(dirname "$0")/.." && pwd)
template=$root/tools/release-drill/rc-consumer
feed=$1
if [[ $feed != public ]]; then feed=$(realpath "$feed"); fi
commit=$(git -C "$root" rev-parse --verify "$2^{commit}")
mkdir -- "$3"
cd -- "$3"
trap 'echo "$?" > exit-code' EXIT
echo "$commit $feed" >source.txt
python3 "$template/check.py" "$feed" "$commit" feed >SHA256SUMS
cp "$template/Program.cs" "$root/global.json" .
cp "$template/Consumer.csproj.in" Consumer.csproj
export NUGET_PACKAGES="$PWD/packages" NUGET_HTTP_CACHE_PATH="$PWD/http-cache" STARLING_MODELS="$PWD/models"
unset HF_TOKEN
sources=(--source https://api.nuget.org/v3/index.json)
if [[ $feed != public ]]; then sources+=(--source "$feed"); fi
dotnet restore -p:WarningsAsErrors=NU1608 --use-lock-file "${sources[@]}" | tee restore.log
dotnet restore -p:WarningsAsErrors=NU1608 --locked-mode --force "${sources[@]}" | tee locked.log
python3 "$template/check.py" "$feed" "$commit" lock | tee graph.log
dotnet build --no-restore -c Release | tee build.log
dotnet bin/Release/net10.0/Consumer.dll qwen4 "$NUGET_PACKAGES/starlings.models.qwenchat/0.6.0/locks" | tee qwen4.log
failed=0
for sample in ocr e5 gliner2; do
    dotnet bin/Release/net10.0/Consumer.dll "$sample" invoice.png expected.txt >"$sample.log" 2>&1 || failed=1
    cat "$sample.log"
done
exit "$failed"
