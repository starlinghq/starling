using System.Buffers.Binary;

namespace Starlings.Quantization;

/// <summary>Portable HT4 pk16 operations. Streams use the original HGN word order, before device packing.</summary>
public static class Ht4
{
    /// <summary>HGN layout identifier for the pk16 four-bit trellis.</summary>
    public const uint Codec = 0x1308;
    /// <summary>Bytes in one circular stream of 256 weights.</summary>
    public const int StreamBytes = 128;
    /// <summary>Number of weights in one circular stream.</summary>
    public const int StreamWeights = 256;

    /// <summary>Evaluates a pk16 codebook entry, including final binary16 rounding.</summary>
    public static float DecodeState(ushort state)
    {
        int a = (state * 0x8d27) & 65535;
        int b = (state * 0xb27b) & 65535;
        int sum = 1024 + (a & 255) + (a >> 8) + (b & 255) + (b >> 8);
        return (float)(Half)((sum * 0.00676727294921875) - 10.3828125);
    }

    /// <summary>Decodes a circular stream in trellis order, before scaling and inverse rotation.</summary>
    public static void Decode(ReadOnlySpan<byte> packed, Span<float> weights)
    {
        Check(packed.Length, weights.Length);
        int state = BinaryPrimitives.ReadUInt16LittleEndian(packed[^4..]) & 4095;
        for (int i = 0; i < StreamWeights; i += 8)
        {
            uint word = BinaryPrimitives.ReadUInt32LittleEndian(packed[(i / 2)..]);
            for (int j = 0; j < 8; j++)
            {
                state = ((state << 4) | (int)(word >> 28)) & 65535;
                weights[i + j] = DecodeState((ushort)state);
                word <<= 4;
            }
        }
    }

    /// <summary>Encodes one already rotated and scaled stream. Experimental greedy reference encoder.</summary>
    /// <remarks>Each trial starts at a different circular seam. Score the actual wrapped
    /// reconstruction, including the first three states affected by the last word.
    /// This does not perform model calibration or train scale vectors.</remarks>
    public static void Encode(ReadOnlySpan<float> weights, Span<byte> packed)
    {
        Check(packed.Length, weights.Length);
        foreach (float weight in weights)
        {
            if (!float.IsFinite(weight))
            {
                throw new ArgumentException("Expected finite weights.", nameof(weights));
            }
        }

        Span<byte> candidate = stackalloc byte[StreamBytes];
        Span<float> decoded = stackalloc float[StreamWeights];
        double best = double.PositiveInfinity;
        for (int start = 0; start < StreamWeights; start += 32)
        {
            int state = 0;
            for (int i = 0; i < StreamWeights; i += 8)
            {
                int index = (i + start) % StreamWeights;
                uint word = 0;
                for (int j = 0; j < 8; j++)
                {
                    int prefix = (state << 4) & 65535;
                    double error = double.PositiveInfinity;
                    for (int digit = 0; digit < 16; digit++)
                    {
                        double difference = Math.Abs((double)weights[index + j] - DecodeState((ushort)(prefix | digit)));
                        if (difference < error)
                        {
                            state = prefix | digit;
                            error = difference;
                        }
                    }

                    word = (word << 4) | (uint)(state & 15);
                }

                BinaryPrimitives.WriteUInt32LittleEndian(candidate[(index / 2)..], word);
            }

            Decode(candidate, decoded);
            double cost = 0;
            for (int i = 0; i < StreamWeights; i++)
            {
                double d = (double)decoded[i] - weights[i];
                cost += d * d;
            }

            if (cost < best)
            {
                best = cost;
                candidate.CopyTo(packed);
            }
        }
    }

    private static void Check(int bytes, int weights)
    {
        if (bytes != StreamBytes || weights != StreamWeights)
        {
            throw new ArgumentException("An HT4 stream contains 128 bytes and 256 weights.");
        }
    }

    /// <summary>Applies an orthonormal Walsh-Hadamard transform to each consecutive 128 values in place.</summary>
    public static void Transform(Span<float> values)
    {
        if (values.Length % 128 != 0)
        {
            throw new ArgumentException("Expected whole 128-element blocks.", nameof(values));
        }

        for (int block = 0; block < values.Length; block += 128)
        {
            var v = values.Slice(block, 128);
            for (int step = 1; step < 128; step *= 2)
            {
                for (int i = 0; i < 128; i += 2 * step)
                {
                    for (int j = i; j < i + step; j++)
                    {
                        (v[j], v[j + step]) = (v[j] + v[j + step], v[j] - v[j + step]);
                    }
                }
            }

            for (int i = 0; i < 128; i++)
            {
                v[i] *= 0.08838834764831844f;
            }
        }
    }

    /// <summary>Reorders dense or down-projection streams into contiguous input tiles for grouped device reads.</summary>
    public static byte[] InterleaveBands(ReadOnlySpan<byte> source, int outputs, int inputs, int experts)
    {
        const int Bytes = 128 * 16 / 2;
        if (outputs <= 0 || outputs % 128 != 0 || inputs <= 0 || inputs % 16 != 0 || experts <= 0 ||
            checked((long)outputs * inputs / 2 * experts) != source.Length)
        {
            throw new ArgumentException("Invalid HT4 tile geometry.", nameof(source));
        }

        int bands = outputs / 128, tiles = inputs / 16;
        byte[] packed = GC.AllocateUninitializedArray<byte>(source.Length);
        int stride = bands * tiles * Bytes;
        for (int start = 0; start < source.Length; start += stride)
        {
            for (int band = 0; band < bands; band++)
            {
                for (int tile = 0; tile < tiles; tile++)
                {
                    int src = start + (((band * tiles) + tile) * Bytes);
                    int dst = start + (((tile * bands) + band) * Bytes);
                    source.Slice(src, Bytes).CopyTo(packed.AsSpan(dst, Bytes));
                }
            }
        }

        return packed;
    }
}
