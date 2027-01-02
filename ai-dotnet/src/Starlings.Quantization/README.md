# Starlings.Quantization

Experimental .NET 10 reference operations for the HT4 pk16 layout (HGN codec `0x1308`). No native runtime is required.

```csharp
using Starlings.Quantization;

float[] values = [.. Enumerable.Range(0, 256).Select(i => MathF.Sin(i))];
var packed = new byte[Ht4.StreamBytes];
var decoded = new float[Ht4.StreamWeights];
Ht4.Encode(values, packed);
Ht4.Decode(packed, decoded);
```

`DecodeState` includes the final half-precision rounding. `Decode` expects 32 little-endian words in file order. It reads each word high nibble first and wraps the low 12 bits of the final word into the first state. The result is in trellis order, before scales and inverse rotation.

`Encode` is an experimental greedy reference for a single normalized stream. Calibration, scale selection and full checkpoint conversion remain outside its scope. `Transform` applies a normalized Walsh-Hadamard transform to each block of 128 floats. `InterleaveBands` rearranges complete 128 by 16 dense or down-projection tiles, preserving expert boundaries. The GPU subsequently pairs words. Fused gate/up projections use their own order.

## Whole dense projections

`Ht4Encoder.Encode(float[] rowMajor, int outputs, int inputs)` fits signed row and column scales from weight energy, rotates both axes, then searches the pk16 trellis with a 16-state beam and repairs the circular seam. It returns HGN-order packed bytes, left and right binary16 scales. Each dimension rounds up to 128. Zero padding is for execution only. This is data-free, lossy quantization. It does not need training samples.

[Convert a safetensors model, reproduce it, and measure quantization error](https://github.com/starlinghq/starling/blob/ai-v0.7.0-preview.3/ai-dotnet/tools/Starlings.Ht4/README.md).
