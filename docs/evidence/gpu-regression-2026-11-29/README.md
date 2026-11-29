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

## Image-gate rerun

After the media fix merged, the [image G1/G2 rerun](image-g1-g2-rerun.md)
at commit `38723da716b8c2c5ffd56f9a370009f1ed6f027e` passed on a Runpod
Secure Cloud RTX 3090 in EU-CZ-1. The protected evidence was verified
against the preceding main commit. All 19 embedding cases passed. The
maximum absolute embedding error was 1.53e-6 against a 1e-5 bound.
The original run passed image G3 and all other profiles' G1–G3 checks.
The evaluator displays the first 16 characters of each candidate
results SHA-256 in its report.

## Soak smoke checks

The first pod's 85-minute workload limit expired after three
ten-minute smoke checks completed. The Secure Cloud pod ran the
remaining checks on the same commit as the image-gate rerun.
Each smoke check requires completed cycles with zero wrong outputs and
zero runtime errors. Growth findings from these short runs are recorded
as observations. The binding G4 protocol uses longer runs.

| Profile | Completed cycles | Smoke result |
| --- | ---: | --- |
| E5 FP32 | 495 | Passed |
| GLiNER2 FP32 | 294 | Passed |
| EmbeddingGemma 2 text FP32 | 213 | Passed |
| EmbeddingGemma 2 image FP32 | 123 | Passed |
| EmbeddingGemma 2 video FP32 | 103 | Passed |
| Qwen3.5 FP32x | 126 | Passed |
| Qwen3.5 FP16x | 202 | Passed |

The [combined harness results](soak-checks.tsv) contain one passed
smoke check per profile. The growth screen flagged an unloaded RSS
increase of 66 MB on E5, loaded GPU memory increases of 378 MB on the
image profile and 415 MB on the video profile, and a loaded RSS increase
of 52 MB on Qwen3.5 FP32x. GLiNER2, EmbeddingGemma 2 text, and Qwen3.5
FP16x passed the short growth screen. Both pods were deleted and their
absence was verified through Runpod v2 REST.
