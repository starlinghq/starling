using System.Text;

namespace Starlings.Weights;

/// <summary>One image, timestamped video frame, or mono audio clip for Gemma 4 12B Unified.
/// Input is decoded media. No codecs, file access or network access are required.</summary>
public sealed class GemmaMedia
{
    /// <summary>Image placeholder in the converted tokenizer.</summary>
    public const int ImageToken = 258880;
    /// <summary>Audio placeholder in the converted tokenizer.</summary>
    public const int AudioToken = 258881;
    /// <summary>Video frame placeholder in the converted tokenizer.</summary>
    public const int VideoToken = 258884;
    private const int Side = 48;
    private const int Patch = Side * Side * 3;
    private const int Samples = 640;

    private readonly float[] _data;

    private GemmaMedia(int token, int columns, int rows, float[] data, TimeSpan? timestamp)
    {
        Token = token;
        Columns = columns;
        Count = columns * rows;
        _data = data;
        Timestamp = timestamp;
    }

    /// <summary>ID repeated once per projected row. Surround these rows with the appropriate boundary tokens.</summary>
    public int Token { get; }
    /// <summary>Number of projected positions, excluding the boundary tokens.</summary>
    public int Count { get; }
    /// <summary>Number of image patches per row, or one for audio.</summary>
    public int Columns { get; }
    /// <summary>Time of a sampled video frame, otherwise null.</summary>
    public TimeSpan? Timestamp { get; }
    /// <summary>Row-major 48 by 48 RGB patches or 640-sample waveform frames, before projection.</summary>
    public ReadOnlySpan<float> Features => _data;

    /// <summary>Expanded text for this input. Separate successive timestamped frames by a space.
    /// Call the media overload of Forward in place of the repeated soft-token IDs only.</summary>
    public string Render()
    {
        var result = new StringBuilder();
        if (Timestamp is { } time)
        {
            result.Append(FormattableString.Invariant($"{(long)time.TotalMinutes:00}:{time.Seconds:00} "));
        }

        bool audio = Token == AudioToken;
        result.Append(audio ? "<|audio>" : "<|image>");
        string placeholder = audio ? "<|audio|>" : Token == VideoToken ? "<|video|>" : "<|image|>";
        for (int i = 0; i < Count; i++)
        {
            result.Append(placeholder);
        }

        return result.Append(audio ? "<audio|>" : "<image|>").ToString();
    }

    /// <summary>Frames 16 kHz mono samples in [-1,1]. Zero pads the final 40 ms frame, up to 30 seconds.</summary>
    public static GemmaMedia Audio(ReadOnlySpan<float> samples)
    {
        if (samples.Length is < 1 or > 750 * Samples)
        {
            throw new ArgumentOutOfRangeException(nameof(samples));
        }

        int count = (samples.Length + Samples - 1) / Samples;
        var frames = new float[count * Samples];
        for (int i = 0; i < samples.Length; i++)
        {
            float sample = samples[i];
            if (!(sample is >= -1 and <= 1))
            {
                throw new ArgumentException("Expected finite normalized PCM.", nameof(samples));
            }

            frames[i] = sample;
        }

        return new GemmaMedia(AudioToken, 1, count, frames, null);
    }

    /// <summary>Resizes tightly packed, top-down RGB24 pixels to a grid of up to 280 patches.</summary>
    public static GemmaMedia Image(ReadOnlySpan<byte> rgb, int width, int height) =>
        Vision(rgb, width, height, null);

    /// <summary>Resizes one sampled RGB24 video frame using the 70-patch video budget.</summary>
    public static GemmaMedia VideoFrame(ReadOnlySpan<byte> rgb, int width, int height, TimeSpan timestamp)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(timestamp, TimeSpan.Zero);
        return Vision(rgb, width, height, timestamp);
    }

    private static GemmaMedia Vision(ReadOnlySpan<byte> rgb, int width, int height, TimeSpan? timestamp)
    {
        if (width is < 1 or > 16384 || height is < 1 or > 16384 || (long)width * height > 33554432 ||
            rgb.Length != width * height * 3)
        {
            throw new ArgumentException("Expected a complete RGB24 image of at most 32 megapixels.", nameof(rgb));
        }

        int budget = timestamp.HasValue ? 70 : 280;
        double scale = Math.Sqrt((double)(budget * Side * Side) / (width * height));
        int columns = Math.Clamp((int)(width * scale / Side), 1, budget);
        int rows = Math.Clamp((int)(height * scale / Side), 1, budget);
        int w = columns * Side, h = rows * Side;
        var patches = new float[columns * rows * Patch];
        var horizontal = Weights(width, w);
        var vertical = Weights(height, h);
        var intermediate = new byte[height * w * 3];
        for (int y = 0; y < height; y++)
        {
            var line = rgb[(y * width * 3)..];
            for (int x = 0; x < w; x++)
            {
                for (int c = 0; c < 3; c++)
                {
                    intermediate[((y * w + x) * 3) + c] = Filter(line[c..], 3, horizontal[x]);
                }
            }
        }

        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                int patch = ((y / Side) * columns) + (x / Side);
                int dst = (patch * Patch) + ((((y % Side) * Side) + (x % Side)) * 3);
                for (int c = 0; c < 3; c++)
                {
                    patches[dst + c] = Filter(intermediate.AsSpan((x * 3) + c), w * 3, vertical[y]) * (1f / 255);
                }
            }
        }

        return new GemmaMedia(timestamp.HasValue ? VideoToken : ImageToken, columns, rows, patches, timestamp);
    }

    private readonly record struct Kernel(int First, double[] Coefficients);

    // Separable antialiased bicubic sampling with half-pixel centers. Renormalize
    // the surviving coefficients at an edge and round to bytes between axes.
    private static Kernel[] Weights(int source, int target)
    {
        double ratio = (double)source / target, radius = Math.Max(1, ratio);
        var kernels = new Kernel[target];
        for (int i = 0; i < target; i++)
        {
            double center = ((i + 0.5) * ratio) - 0.5;
            int first = Math.Max(0, (int)Math.Ceiling(center - (2 * radius)));
            int end = Math.Min(source, (int)Math.Floor(center + (2 * radius)) + 1);
            var coeff = new double[end - first];
            double sum = 0;
            for (int j = 0; j < coeff.Length; j++)
            {
                double d = Math.Abs(first + j - center) / radius;
                coeff[j] = d <= 1 ? (((1.5 * d) - 2.5) * d * d) + 1 : ((((-0.5 * d) + 2.5) * d - 4) * d) + 2;
                sum += coeff[j];
            }

            for (int j = 0; j < coeff.Length; j++)
            {
                coeff[j] /= sum;
            }

            kernels[i] = new(first, coeff);
        }

        return kernels;
    }

    private static byte Filter(ReadOnlySpan<byte> input, int stride, Kernel kernel)
    {
        double sum = 0;
        for (int i = 0; i < kernel.Coefficients.Length; i++)
        {
            sum += input[(kernel.First + i) * stride] * kernel.Coefficients[i];
        }

        return (byte)Math.Clamp((int)(sum + 0.5), 0, 255);
    }
}
