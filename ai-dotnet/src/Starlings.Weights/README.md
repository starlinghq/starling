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
