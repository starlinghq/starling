#!/usr/bin/env bash
# Run after the full Linux drill, on the same checkout.
set -euo pipefail
scope=tools/release-drill/rc-consumer/packages.py
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
sha="$(git rev-parse HEAD)"
feed="$work/packages"
python3 -I "$scope" select 0.6.0 "$sha" artifacts/release-drill-ai "$feed" >"$work/expected"
check() { python3 -I "$scope" verify "$1" "$2" "$feed"; }
reject() {
    if check "$@" > /dev/null; then
        echo "incorrect release set accepted" >&2
        exit 1
    fi
}
check 0.6.0 "$sha" | cmp - "$work/expected"
reject 0.6.1 "$sha"
reject 0.6.0 0000000000000000000000000000000000000000
symbols=Starlings.Models.PaddleOcr.0.6.0.snupkg
mv "$feed/$symbols" "$work/"
reject 0.6.0 "$sha"
mv "$work/$symbols" "$feed/"
for pkg in Starlings.Models.QwenChat Starlings.Generation.Abstractions; do
    archive="$pkg.0.6.0.nupkg"
    mv "$feed/$archive" "$work/"
    reject 0.6.0 "$sha"
    mv "$work/$archive" "$feed/"
done
cp artifacts/release-drill-ai/Starlings.Models.Lfm3.0.6.0.nupkg "$feed/"
reject 0.6.0 "$sha"
echo "CPU scope checks passed"
