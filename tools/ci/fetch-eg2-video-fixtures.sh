#!/usr/bin/env bash
# Download the private qualification fixture revision using the Hugging Face CLI.
set -euo pipefail

if [[ $# != 1 && ! ( $# == 2 && $2 == --verify-only ) ]]; then
    echo "usage: fetch-eg2-video-fixtures.sh <bundle dir> [--verify-only]" >&2
    exit 2
fi
bundle=$1
repo=Starlinghq/embeddinggemma-2-video-fixtures
revision=0fd1580b2df78714ba2eee85b7bf147ebbdfdeec
manifest_sha256=c458d1f77111d00d9c3980ba0d250a46d35fd21dd9ee47dfd09425267d8f16a9

if [[ ${2:-} != --verify-only ]]; then
    mkdir -p -- "$bundle"
    cd -- "$bundle"
    hf download "$repo" --repo-type dataset --revision "$revision" --local-dir "$PWD"
else
    cd -- "$bundle"
fi
printf '%s  SHA256SUMS\n' "$manifest_sha256" | sha256sum --strict -c -
sha256sum --strict -c SHA256SUMS
