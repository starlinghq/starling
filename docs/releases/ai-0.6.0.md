# Starlings 0.6.0 · Linux x64 CPU

The 0.6.0 release scope covers only the following eight net10.0 packages.
The release exception covers support for this version only. Provider APIs remain in the assemblies.
Use Microsoft.ML.OnnxRuntime 1.30.0 CPU natives. Model assets require explicit acquisition.
The shared packages carry no independent model qualification.

## Packages

| Package | Version | Change since 0.5.0 |
| --- | --- | --- |
| `Starlings.Runtime.Onnx` | 0.6.0 | `OnnxSessionOptions.ApplyGlibcMmapThreshold`, `GlibcMallocThreshold`, `OnnxSessionDiagnostics.GlibcMmapThresholdDiagnostic` (opt-in, #178); README maturity table lists `ppocrv5-mobile/onnx-fp32-cpu` |
| `Starlings.Acquisition` | 0.6.0 | Shared acquisition API for the three CPU profiles in scope |
| `Starlings.Models.Abstractions` | 0.6.0 | `ModelProfileCapabilities.Generation` (`ProfileGeneration`, Experimental, #177) |
| `Starlings.Models.E5` | 0.6.0 | `E5EncoderOptions.MaxSequenceLength` bounded to 2 to 512 (throws `ArgumentOutOfRangeException` outside) |
| `Starlings.Models.Gliner2` | 0.6.0 | CPU profile drops the `MALLOC_MMAP_THRESHOLD_` deployment requirement (#178; CUDA keeps it); tokenizer 0.3.6 |
| `Starlings.Models.PaddleOcr` | 0.6.0 | **new in the publishable set** (PP-OCRv5 mobile OCR, Experimental, #223) |
| `Starlings.Generation.Abstractions` | 0.6.0 | Generation contracts used by QwenChat, with Microsoft.Extensions.AI.Abstractions 10.10.1 as the minimum |
| `Starlings.Models.QwenChat` | 0.6.0 | Experimental Qwen4-35B-A3B acquisition bundles and earlier Qwen definitions |

QwenChat adds seven pinned weight sets (FROST3, FROST3.5, FROST4, Halogen HT4 abliterated,
UD-Q6-K-XL, Q8-0 and BF16). It includes JSON locks and the `Qwen4Bundle` API. It does not
include weights, the [standalone tools](https://github.com/starlinghq/starling/releases/tag/qwen4-tools-v0.1.0)
or a decoder. External server smoke results do not qualify in-process inference, CUDA or HIP.
QwenChat and Generation.Abstractions also pin Starlings.Tokenizers [0.3.6].
Keep applications using QwenChat.OnnxGenAI 0.5.0 on matching 0.5.0 dependencies.

The Stable CPU profiles in scope are multilingual-e5-small/onnx-fp32-cpu and gliner2-base-v1/onnx-fp32-cpu.
PP-OCRv5 mobile (ppocrv5-mobile/onnx-fp32-cpu) is Experimental. Its invoice test is development evidence.
E5 and GLiNER2 pin the published Starlings.Tokenizers [0.3.6]. OCR has no tokenizer dependency.
Keep exact [0.6.0] sibling pins together. An application using any deferred 0.5.0 sibling must keep
its compatible package set or isolate the 0.6.0 consumer. No existing version or hosted asset changes.

**Mixed applications.** In a clean local feed containing both versions, PaddleOCR and GLiNER2 0.6.0
restored together. Combining PaddleOCR 0.6.0 with EmbeddingGemma2 0.5.0 produced NU1608 for
Acquisition, Models.Abstractions and Runtime.Onnx. NuGet resolved all three at 0.6.0 despite
EmbeddingGemma2's exact 0.5.0 pins. Even locked restore warned and exited zero by default.
Treating NU1608 as an error rejected that graph. Keep existing 0.5.0 applications on their own
locks. A standalone ReceiptReader still needs verification against the published packages.

## Deferred packages

The full compatibility drill still builds these 20 packages. None is in the publication artifact.

- `Starlings.Models.E5.Extensions.AI`
- `Starlings.Models.E5.MLNet`
- `Starlings.Runtime.OnnxWeb`
- `Starlings.Runtime.OnnxWeb.WebGpu`
- `Starlings.Models.E5.Browser`
- `Starlings.Generation.OnnxGenAI`
- `Starlings.Models.Qwen35`
- `Starlings.Models.Qwen35.OnnxGenAI`
- `Starlings.Models.Qwen35.Extensions.AI`
- `Starlings.Models.EmbeddingGemma2`
- `Starlings.Models.EmbeddingGemma2.Extensions.AI`
- `Starlings.Models.EmbeddingGemma2.MLNet`
- `Starlings.Models.EmbeddingGemma2.Imaging.SkiaSharp`
- `Starlings.Models.EmbeddingGemma2.Video.FFmpeg`
- `Starlings.Models.EmbeddingGemma2.Video.FFmpeg9`
- `Starlings.Models.Kev`
- `Starlings.Models.Kev.Onnx`
- `Starlings.Models.QwenChat.OnnxGenAI`
- `Starlings.Models.Bert`
- `Starlings.Models.Lfm3`

Whisper remains source only. The [earlier full-train proposal](https://github.com/starlinghq/starling/blob/eaedfb82b08454a86fad5c64d8d9a085edbd3915/docs/releases/ai-0.6.0.md)
records the deferred changes. Its publish list and historical evidence do not apply to this release.

## Release decision and evidence

- No CUDA claims. Preserve the failed [image repeatability run](https://github.com/starlinghq/starling/issues/364)
  at 429cd287ee801d0243fd42ec80e64d72667fda94. Replay and candidate RTX 3090 qualification remain pending.
- No EmbeddingGemma 2 or video qualification. The sequential FFmpeg comparison first differs at
  commons-video-02 frame 16. G2 needs a larger worker. The earlier CPU G3 pass cannot cover those gaps.
- Keep the LFM3 pins. [Drift review](https://github.com/starlinghq/starling/issues/370) and qualification
  remain separate. No references, numeric budgets or profile maturities change.
- Before approval, attach the exact commit, hashes, Linux consumer results including all seven packaged Qwen4 locks, CPU model tests, E5 and GLiNER2
  G1–G3 and one-hour soaks to [#369](https://github.com/starlinghq/starling/issues/369).
  The selected artifact must contain exactly eight packages and eight symbol archives.
  See the [consumer drill](https://github.com/starlinghq/starling/blob/main/tools/README.md#release-drill-rcsh).
- The [single-owner exception](https://github.com/starlinghq/starling/issues/207) remains.
  Independent review, required CI and separate maintainer tag and publication approval remain necessary.
  After publication repeat the locked public restore before downstream adoption.
