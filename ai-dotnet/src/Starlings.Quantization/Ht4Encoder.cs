using System.Buffers.Binary;

namespace Starlings.Quantization;

/// <summary>One HGN dense projection with signed binary16 input and output scales.</summary>
public sealed record Ht4Projection(byte[] Packed, Half[] Left, Half[] Right);

/// <summary>Experimental, data-free HT4 encoder for dense linear projections.</summary>
public static class Ht4Encoder
{
    private const int Beam = 16;
    private static readonly float[] Book = [.. Enumerable.Range(0, 65536).Select(i => Ht4.DecodeState((ushort)i))];
    private static readonly ushort[] Neighbors = BuildNeighbors();

    // Each prefix has 16 continuations. Cache the closest four for each bin,
    // then score them using the original value. The same table is used for every tile.
    private static ushort[] BuildNeighbors()
    {
        var table = new ushort[4096 * 256];
        Span<float> errors = stackalloc float[16];
        Span<int> digits = stackalloc int[16];
        for (int prefix = 0; prefix < 4096; prefix++)
        {
            for (int bin = 0; bin < 256; bin++)
            {
                float value = (bin - 128) / 40f;
                for (int i = 0; i < 16; i++)
                {
                    errors[i] = Math.Abs(value - Book[(prefix * 16) + i]);
                    digits[i] = i;
                }

                errors.Sort(digits);
                table[(prefix * 256) + bin] = (ushort)(digits[0] | (digits[1] << 4) | (digits[2] << 8) | (digits[3] << 12));
            }
        }

        return table;
    }

    private static float Square(float x) => x * x;

    // Retain distinct suffixes (only the last 12 bits affect the next transition).
    // Back-pointers use the high nibble for the parent and the low one for the digit.
    private static void EncodeTile(ReadOnlySpan<float> values, Span<byte> packed)
    {
        Span<byte> paths = stackalloc byte[256 * Beam];
        Span<int> states = stackalloc int[Beam];
        Span<int> next = stackalloc int[Beam];
        Span<float> costs = stackalloc float[Beam];
        Span<float> best = stackalloc float[Beam];
        states[0] = 0;
        costs[0] = 0;
        int count = 1;
        for (int i = 0; i < 256; i++)
        {
            float x = values[i];
            int bin = Math.Clamp((int)MathF.Round(x * 40) + 128, 0, 255);
            int n = 0;
            var links = paths.Slice(i * Beam, Beam);
            for (int j = 0; j < count; j++)
            {
                float cost = costs[j];
                if (n == Beam && cost >= best[^1])
                {
                    break;
                }

                int prefix = states[j];
                int choices = Neighbors[(prefix * 256) + bin];
                for (int t = 0; t < 4; t++, choices >>= 4)
                {
                    int digit = choices & 15;
                    int state = (prefix << 4) | digit;
                    float score = cost + Square(x - Book[state]);
                    if (n == Beam && score >= best[^1])
                    {
                        continue;
                    }

                    int suffix = state & 4095;
                    int slot = next[..n].IndexOf(suffix);
                    if (slot < 0)
                    {
                        slot = Math.Min(n, Beam - 1);
                        n = Math.Min(Beam, n + 1);
                    }
                    else if (best[slot] <= score)
                    {
                        continue;
                    }

                    while (slot > 0 && score < best[slot - 1])
                    {
                        best[slot] = best[slot - 1];
                        next[slot] = next[slot - 1];
                        links[slot] = links[slot - 1];
                        slot--;
                    }

                    best[slot] = score;
                    next[slot] = suffix;
                    links[slot] = (byte)((j << 4) | digit);
                }
            }

            count = n;
            next.CopyTo(states);
            best.CopyTo(costs);
        }

        int parent = 0;
        for (int i = 255; i > 0; i -= 8)
        {
            uint word = 0;
            for (int j = 0; j < 8; j++)
            {
                int link = paths[((i - j) * Beam) + parent];
                word |= (uint)(link & 15) << (j * 4);
                parent = link >> 4;
            }

            BinaryPrimitives.WriteUInt32LittleEndian(packed[((i - 7) / 2)..], word);
        }

        // The circular seam changes exactly three states. Solve the last
        // three digits jointly against both sides, holding the rest fixed.
        uint tail = BinaryPrimitives.ReadUInt32LittleEndian(packed[124..]) & ~4095u;
        uint head = BinaryPrimitives.ReadUInt32LittleEndian(packed) >> 20;
        float minimum = float.PositiveInfinity;
        uint winner = 0;
        for (uint s = 0; s < 4096; s++)
        {
            uint a = tail | s;
            uint b = (s << 12) | head;
            float error = Square(values[253] - Book[(a >> 8) & 65535]) +
                Square(values[254] - Book[(a >> 4) & 65535]) + Square(values[255] - Book[a & 65535]) +
                Square(values[0] - Book[b >> 8]) + Square(values[1] - Book[(b >> 4) & 65535]) +
                Square(values[2] - Book[b & 65535]);
            if (error < minimum)
            {
                minimum = error;
                winner = a;
            }
        }

        BinaryPrimitives.WriteUInt32LittleEndian(packed[124..], winner);
    }

    /// <summary>Quantizes a row-major matrix. Pads both axes to H128, fits separable scales,
    /// rotates both axes, then encodes independent 16 by 16 streams in HGN band order.</summary>
    public static Ht4Projection Encode(float[] matrix, int outputs, int inputs)
    {
        ArgumentNullException.ThrowIfNull(matrix);
        if (outputs <= 0 || inputs <= 0 || checked(outputs * inputs) != matrix.Length ||
            Array.Exists(matrix, x => !float.IsFinite(x)))
        {
            throw new ArgumentException("Expected a finite rectangular matrix.", nameof(matrix));
        }

        int n = checked(outputs + 127) & ~127, k = checked(inputs + 127) & ~127;
        var packed = new byte[checked(n * k) / 2];
        var left = new Half[k];
        var right = new Half[n];
        var energy = new double[inputs];
        for (int i = 0; i < matrix.Length; i++)
        {
            energy[i % inputs] += (double)matrix[i] * matrix[i];
        }

        double rms = Math.Sqrt(energy.Sum() / matrix.Length);
        uint seed = 0x7f4a7c15;
        Half Scale(double value)
        {
            seed = (seed * 1664525u) + 1013904223u;
            Half scale = (Half)((seed >> 31) == 0 ? value : -value);
            return Half.IsFinite(scale) && scale != (Half)0 ? scale :
                throw new ArgumentException("Scale outside binary16 range.", nameof(matrix));
        }

        for (int j = 0; j < inputs; j++)
        {
            left[j] = Scale(rms == 0 ? 1 : Math.Clamp(Math.Sqrt(energy[j] / outputs) / rms, 0.125, 8));
        }

        for (int i = 0; i < outputs; i++)
        {
            double sum = 0;
            for (int j = 0; j < inputs; j++)
            {
                double x = matrix[(i * inputs) + j] / (double)left[j];
                sum += x * x;
            }

            // Map the rotated weights to the approximate variance of pk16.
            right[i] = sum == 0 ? (Half)0 : Scale(1.12 * Math.Sqrt(sum / inputs));
        }

        Parallel.For(0, n / 128, band =>
        {
            var rows = new float[128 * k];
            for (int r = 0; r < 128; r++)
            {
                int row = (band * 128) + r;
                if (right[row] != (Half)0)
                {
                    for (int j = 0; j < inputs; j++)
                    {
                        rows[(r * k) + j] = matrix[(row * inputs) + j] / ((float)right[row] * (float)left[j]);
                    }
                }
            }

            Ht4.Transform(rows);
            Span<float> column = stackalloc float[128];
            Span<float> tile = stackalloc float[256];
            for (int col = 0; col < k; col += 16)
            {
                for (int j = 0; j < 16; j++)
                {
                    for (int r = 0; r < 128; r++)
                    {
                        column[r] = rows[(r * k) + col + j];
                    }

                    Ht4.Transform(column);
                    for (int r = 0; r < 128; r++)
                    {
                        rows[(r * k) + col + j] = column[r];
                    }
                }

                for (int t = 0; t < 8; t++)
                {
                    for (int word = 0; word < 32; word++)
                    {
                        int row = (t * 16) + (word % 16);
                        rows.AsSpan((row * k) + col + ((word / 16) * 8), 8).CopyTo(tile[(word * 8)..]);
                    }

                    int offset = (((band * k) + col) * 64) + (t * 128);
                    EncodeTile(tile, packed.AsSpan(offset, 128));
                }
            }
        });
        return new Ht4Projection(packed, left, right);
    }
}
