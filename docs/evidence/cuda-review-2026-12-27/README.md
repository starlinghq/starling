# Local CUDA review, 2026-12-27

All seven existing Stable CUDA profiles passed their protected G1/G2/G3 comparisons on the RTX 3090. The image soak subsequently returned **two wrong outputs**, tracked in [#364](https://github.com/starlinghq/starling/issues/364). This unresolved repeatability failure means this evidence does **not** establish a passing qualification run. No support status, protected fixture, tolerance, gate record or model artifact changes here.

## Sources and environment

- Linux x64, Intel i7-5820K, RTX 3090 24 GB, driver 615.78.08. Explicit `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`. The RTX 4060 Ti was used only for the separate E5 test-isolation check.
- ONNX Runtime 1.30.0, GenAI 0.17.1, .NET 10.0.14; CUDA libraries from the hash-locked EmbeddingGemma 2 CUDA reference requirements. TF32 disabled and checked through the session diagnostics.
- Initial run: `f54fc4f1e8a10560f45b0000f306b08a4392dbfc`, ten-minute soaks, [raw summary](cuda/summary.tsv), [environment](cuda/environment.txt.gz).
- Rerun: `3ccd25e5ee156a84e0a4c6a95c8315fcdbd7760e`, one-minute soaks, [raw summary](cuda-rerun/summary.tsv), [environment](cuda-rerun/environment.txt.gz). This changes prerequisite-build handling; inference code is unchanged. Models, image/video tensor fixtures and FFmpeg inputs were acquired and verified before evaluation.
- Corrected E5 test: `b5621bc2a568f496360aa21cd294cc1c82ffafac` ([#360](https://github.com/starlinghq/starling/pull/360)); other CUDA modules and gates use the rerun checkout. The aggregate below combines these separate runs explicitly.

The initial fidelity-tool build [failed with MSBuild child-node exit MSB4166](cuda/build-fidelity.log), and the old harness continued with missing producer binaries. That run exited 1. [#358](https://github.com/starlinghq/starling/pull/358) now stops before evaluation when a prerequisite build fails; its regression test demonstrates the earlier behavior. All four bounded prerequisite builds passed on the rerun. The rerun also exited 1: the old E5 probe failed, and the image soak failed. Neither raw summary has been edited.

## CUDA tests

The original E5 module's device-wide synchronization probe measured concurrent work from another collection: one of 300 drains exceeded its 2 ms bound ([initial TRX](cuda/tests/E5.trx.gz), [rerun TRX](cuda-rerun/tests/E5.trx.gz)). Its isolated rerun passed. #360 prevents other collections from sharing that measurement; the bound, sample count and explicit concurrent-inference tests remain unchanged. The complete corrected E5 module passed on both GPUs: [3090 log](e5-probe-isolated-3090.log), [4060 Ti log](e5-probe-isolated-4060ti.log).

| Module | Passed | Skipped | Failed | Source |
| --- | ---: | ---: | ---: | --- |
| E5 | 10 | 1 | 0 | corrected test, `b5621bc` |
| GLiNER2 | 8 | 0 | 0 | rerun, `3ccd25e` |
| EmbeddingGemma 2 | 29 | 0 | 0 | rerun, `3ccd25e` |
| Qwen 3.5 | 116 | 0 | 0 | rerun, `3ccd25e` |
| Kev 0.8B/4B | 16 | 0 | 0 | rerun, `3ccd25e` |

**179 passed, one expected skip, zero failures** across the aggregate. The skipped missing-provider negative test requires an environment where CUDA cannot load; CUDA is available here. This is not an all-in-one passing harness run. Raw TRX files are in [tests/](tests/), compressed without changing their contents; [check-trx output](combined-cuda-tests.txt) verifies that every module executed passing tests.

## Protected comparisons

| Profile | G1 | G2 | G3 |
| --- | --- | --- | --- |
| `multilingual-e5-small/onnx-fp32-cuda` | pass | pass | pass |
| `gliner2-base-v1/onnx-fp32-cuda` | pass | pass | pass |
| `embeddinggemma-2/onnx-fp32-cuda` | pass | pass | pass |
| `embeddinggemma-2/image-fp32-cuda` | pass | pass | pass |
| `embeddinggemma-2/video-fp32-cuda` | pass | pass | pass |
| `qwen3.5-0.8b/ortgenai-fp32x-cuda` | pass | pass | pass |
| `qwen3.5-0.8b/ortgenai-fp16x-cuda` | pass | pass | pass |

All 19 evaluator reports are retained under [cuda-rerun/gates/](cuda-rerun/gates/), including input digests, producer commits, environments, metrics and gate decisions. These use the existing protected release inputs and bounds, without new reference adoption or promotion.

## Soak smoke checks and open failure

Both runs are shorter than the binding one-hour G4 protocol. The existing harness treats their growth fits as nonbinding screens, while wrong outputs or unexpected errors still fail a smoke check. Raw reports preserve every verdict, including growth warnings.

| Workload | Ten-minute cycles | Ten-minute wrong/errors | One-minute cycles | One-minute wrong/errors |
| --- | ---: | --- | ---: | --- |
| E5 | 299 | 0 / 0 | 27 | 0 / 0 |
| GLiNER2 | 163 | 0 / 0 | 15 | 0 / 0 |
| EmbeddingGemma 2 text | 135 | 0 / 0 | 12 | 0 / 0 |
| EmbeddingGemma 2 image | 140 | 0 / 0 | 12 | **2 / 0** |
| EmbeddingGemma 2 video | 123 | 0 / 0 | 10 | 0 / 0 |
| Qwen fp32x | 155 | 0 / 0 | 13 | 0 / 0 |
| Qwen fp16x | 237 | 0 / 0 | 14 | 0 / 0 |

E5's ten-minute raw growth screen flags loaded GPU growth of 34 MiB. The one-minute E5 screen flags working-set/anonymous-memory growth; the one-minute text screen flags managed-heap growth. These short observations neither demonstrate a leak nor qualify G4. GLiNER2 and video retain their harness-prescribed `MALLOC_MMAP_THRESHOLD_=65536`; other workloads use the defaults recorded in each raw manifest.

The image failure is in [the raw one-minute report](cuda-rerun/soak/embeddinggemma2-image/embeddinggemma2-image-20261227T180344Z.json.gz): cycle 4, inputs 1 and 2, max absolute differences `1.022e-4` and `1.216e-4`, above the unchanged `1e-4` repeatability bound. The reference is the first cycle on the same provider. There were 48 checked normal requests, 12 cancelled long requests and zero unexpected errors. Passing protected image comparisons measure a different property and do not clear this failure.

Three two-minute controls used the original soak tool and runtime, with the bound unchanged. All passed, so they have not isolated the cause. No runtime repair has been attempted.

| Callers | Deadlines | Reload cycles | Checked requests | Wrong/errors | Raw report |
| ---: | --- | ---: | ---: | --- | --- |
| 1 | disabled | 26 | 130 | 0 / 0 | [serial, no deadline](image-serial-no-deadline/embeddinggemma2-image-20261227T181303Z.json.gz) |
| 2 | disabled | 27 | 135 | 0 / 0 | [concurrent, no deadline](image-concurrent-no-deadline/embeddinggemma2-image-20261227T182255Z.json.gz) |
| 1 | enabled | 22 | 88 | 0 / 0 | [serial, deadline](image-serial-deadline/embeddinggemma2-image-20261227T182519Z.json.gz) |

The corresponding stdout logs are alongside the report directories. No passing control supersedes the failed original smoke check.

A separate [vector-capture diagnostic](image-vector-capture/Program.cs), using the original compiled CUDA model/runtime assemblies, completed 60 reload cycles and 240 checked embeddings. Every vector was bit-identical to its first-cycle reference. The program uses two callers, the same synthetic images and six-image cancellation batch, but a deterministic cycle-based delay rather than the soak's worker-dependent random delay. It checks sequentially after a mismatch and records both vectors; no mismatch occurred. It does not sample memory and is not G4. Retained: [all comparisons](image-vector-capture/results.jsonl.gz), [assembly digests](image-vector-capture/binaries.sha256), [clean build log](image-vector-capture/build.log). This passing diagnostic does not establish a cause or repair.

## Reproduce

Use the locked model cache and image/video fixture locations required by `tools/cuda-qualification-local.sh`. The workstation's CUDA libraries came from its pinned wheel environment:

```sh
bash tools/cuda-qualification-local.sh --gpu 0 <output-directory> 10m
```

For the intermittent image failure alone, build the CUDA soak tool with locked restore, at most two workers and build servers disabled, then run with the pinned CUDA libraries on `LD_LIBRARY_PATH` and locked assets through `STARLING_MODELS`:

```sh
dotnet build ai-dotnet/tools/Starlings.Soak.Tool -c Release \
  -p:UseCuda=true -p:RestoreLockedMode=true -m:2 \
  --disable-build-servers -p:UseSharedCompilation=false -o <soak-build>
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  dotnet <soak-build>/Starlings.Soak.Tool.dll embeddinggemma2-image \
  --cuda --duration 10m --out <raw-report-directory>
```

The synthetic images and six-image deadline batch are defined in `EmbeddingGemma2ImageWorkload`; no image decoder or external input download is involved once the locked graphs are present. A passing rerun alone cannot close #364. Capture the mismatching vectors, identify the cause and validate its repair against the existing bounds. No threshold or fixture changes belong to that repair.
