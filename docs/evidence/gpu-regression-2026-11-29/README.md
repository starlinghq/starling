# Runpod RTX 3090 qualification, 2026-11-29

Run of `tools/cuda-qualification-local.sh --gpu 0 /work/reports` at commit
`baa8e5c2b6ee4708b3789f81aa133292ee1f6e77` on a Runpod Community Cloud
NVIDIA GeForce RTX 3090, driver 580.126.09, with .NET SDK 10.0.100.
Runpod's v2 control plane provisioned the pod. The public model artifacts
and both Kev bundles passed verification against their locks.

## CUDA test projects

| Project | Passed | Skipped | Failed |
| --- | ---: | ---: | ---: |
| E5 | 10 | 1 | 0 |
| GLiNER2 | 8 | 0 | 0 |
| EmbeddingGemma 2 | 21 | 8 | 0 |
| Qwen3.5 | 116 | 0 | 0 |
| Kev | 16 | 0 | 0 |
| Total | 171 | 9 | 0 |

Every expected assembly produced a TRX report and passed at least one
test. The [TRX checker output](cuda-tests.md) records the per-assembly
verdicts. The E5 skip was the missing-CUDA-provider test. Eight
EmbeddingGemma 2 tests skipped. The harness recorded the unavailable
`STARLING_EMBEDDINGGEMMA2_VIDEO_TENSORS` input as `not-run`.

## Release gates

| Profile | G1 and G2 | G3 |
| --- | --- | --- |
| E5 FP32 | Passed | Passed |
| GLiNER2 FP32 | Passed | Passed |
| EmbeddingGemma 2 text FP32 | Passed | Passed |
| EmbeddingGemma 2 image FP32 | No report | Passed |
| EmbeddingGemma 2 video FP32 | Passed | Passed |
| Qwen3.5 FP32x | Passed | Passed |
| Qwen3.5 FP16x | Passed | Passed |

The [harness snapshot](release-checks.tsv) covers model acquisition, test
projects and release gates through the start of the soak phase. Kev runs
its CUDA test project in this harness.

The image G1/G2 producer returned exit 70. The original fetcher could
leave out `commons-image-00.jpg` after Wikimedia Commons replaced the
current file on 2026-11-08. The June 29 upload remains available from
Commons history. The replacement has SHA-1
`ad0441d0a533901e23c2b6ce4b8728a5c47db9cd`. The recovered archive has the
protected SHA-1 `98baa70ecb825201950e8fd62ba7a6991aa3ea27` and size
9,279,797 bytes. All 16 protected images decoded locally with the
release producer's 80-million-pixel limit after recovering the archive.

The fetcher now checks Commons history for the pinned timestamp if the
current file differs. It verifies the archive's hash, size and license
metadata before using its URL. Protected fixtures and tolerances remain
at the original revisions. The CUDA harness refreshes the media cache
when the media list or fetcher changes, including caches built before
archive recovery. Future producer failures print the tail of the
producer log to make missing inputs and runtime failures visible.
