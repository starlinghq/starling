# Starlings.Weights

Experimental .NET 10 reader for the little-endian HGN1 v2 tensor layouts used by the Qwen4 HT4 text bundle. No native runtime is required.

```csharp
using Starlings.Weights;

using var weights = new HgnFile(path);
foreach (var entry in weights.Tensors)
    Console.WriteLine($"{entry.Name} {entry.Bytes} bytes");
weights.Verify();
```

Open an immutable file after verifying its SHA-256 against a trusted asset lock. Opening validates the directory, layout and byte ranges. `Verify` checks all tensor XOR32 values with bounded scratch space. `Read` copies and checks one tensor that fits in a managed array. For large tables use `ReadSlice` with a tensor-relative byte offset and a caller-owned buffer. Call `MapTable()` first for demand paging. Slices skip checksum verification.

Use a single owner and dispose after the last read. Unsupported layouts fail closed. No files are downloaded or included.

## Converted dense models

`DenseBundle.Open(directory, manifestSha256)` checks the optional trusted manifest digest, the version and geometry, model and tokenizer hashes, and the complete tensor layout. Use `DenseProfile.Tensors()` to enumerate the logical shapes before padding. A digest stored beside a model detects accidental changes. Pin the manifest hash separately to authenticate a distribution.

[Convert and verify a local checkpoint](https://github.com/starlinghq/starling/blob/ai-v0.7.0-preview.2/ai-dotnet/tools/Starlings.Ht4/README.md).
