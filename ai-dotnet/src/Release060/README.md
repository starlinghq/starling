# Starlings 0.6.0 · Linux x64 CPU

This release covers CPU inference on Linux x64 only. Shared APIs still expose other providers.
CUDA, video and every profile outside the table below are outside this release's support scope.
PaddleOCR remains Experimental. Its invoice smoke test does not establish model qualification.

Use .NET 10 and add Microsoft.ML.OnnxRuntime 1.30.0 to the application for inference.
Install only the model packages you need at exactly 0.6.0. NuGet resolves their matching
Starlings.Acquisition, Starlings.Models.Abstractions and Starlings.Runtime.Onnx dependencies.
Mixing 0.5.0 and 0.6.0 siblings in one application conflicts with exact version pins.
E5 and GLiNER2 also require Starlings.Tokenizers 0.3.6. Model weights are acquired separately.

<!-- catalog:maturity profiles=gliner2-base-v1/onnx-fp32-cpu,multilingual-e5-small/onnx-fp32-cpu,ppocrv5-mobile/onnx-fp32-cpu -->
Maturity is per profile, generated from the registry manifests by `model-pipeline catalog` (do not edit this table by hand). Gates, evidence and capabilities per profile: the [model catalog](https://github.com/starlinghq/starling/blob/main/docs/catalog/README.md).

| Profile | Maturity | Platforms |
| --- | --- | --- |
| `gliner2-base-v1/onnx-fp32-cpu` | stable | linux-x64 cpu: supported |
| `multilingual-e5-small/onnx-fp32-cpu` | stable | linux-x64 cpu: supported |
| `ppocrv5-mobile/onnx-fp32-cpu` | experimental | linux-x64 cpu: experimental |
<!-- /catalog:maturity -->

## Qwen4 asset acquisition

Install `Starlings.Models.QwenChat` 0.6.0 for the seven Experimental Qwen4-35B-A3B locks.
NuGet brings in Generation.Abstractions and Acquisition 0.6.0, Tokenizers 0.3.6 and
Microsoft.Extensions.AI.Abstractions 10.10.1 or later. This path requires no ONNX runtime.

```csharp
using Starlings.Models.QwenChat;

foreach (var bundle in Qwen4Bundle.All)
    Console.WriteLine($"{bundle.Id} {bundle.Lock.TotalSize} bytes");
```

Pass a selected lock to `ModelAssetStore.DownloadAsync` for explicit acquisition.
See the [hardware guide](https://github.com/starlinghq/starling/blob/main/ai-dotnet/tools/Starlings.Qwen4.Chat/README.md)
before downloading. Weights, CLI tools and inference engines are separate. No Qwen4 inference profile is qualified here.

## Usage

The following links describe the APIs across versions. Only their CPU instructions apply here.

- [Starlings.Acquisition](https://github.com/starlinghq/starling/tree/main/ai-dotnet/src/Starlings.Acquisition) for model downloads and cache verification
- [Starlings.Models.Abstractions](https://github.com/starlinghq/starling/tree/main/ai-dotnet/src/Starlings.Models.Abstractions) for shared model contracts
- [Starlings.Runtime.Onnx](https://github.com/starlinghq/starling/tree/main/ai-dotnet/src/Starlings.Runtime.Onnx) for CPU session options
- [Starlings.Models.E5](https://github.com/starlinghq/starling/tree/main/ai-dotnet/src/Starlings.Models.E5) for multilingual embeddings
- [Starlings.Models.Gliner2](https://github.com/starlinghq/starling/tree/main/ai-dotnet/src/Starlings.Models.Gliner2) for English entity extraction
- [Starlings.Models.PaddleOcr](https://github.com/starlinghq/starling/tree/main/ai-dotnet/src/Starlings.Models.PaddleOcr) for text detection and recognition from decoded pixels
- [Release scope and limitations](https://github.com/starlinghq/starling/blob/main/docs/releases/ai-0.6.0.md)

For OCR files, skip the EmbeddingGemma2 imaging adapter mentioned in the source guide.
The [package consumer](https://github.com/starlinghq/starling/tree/main/tools/release-drill/rc-consumer)
uses SkiaSharp and SkiaSharp.NativeAssets.Linux.NoDependencies 4.153.1 directly.
With a loaded PaddleOcrEngine and a valid image path, decode unpremultiplied RGBA pixels as follows.

```csharp
using var codec = SKCodec.Create(path);
using var decoded = SKBitmap.Decode(codec,
    new SKImageInfo(codec.Info.Width, codec.Info.Height, SKColorType.Rgba8888, SKAlphaType.Unpremul));
var lines = engine.Recognize(PaddleOcrImage.FromRgba32(
    decoded.Width, decoded.Height, decoded.GetPixelSpan(), decoded.RowBytes));
```
