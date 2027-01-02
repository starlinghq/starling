using System.Runtime.InteropServices;
using Starlings.Weights;
using static Starlings.Weights.DenseProfile;

#if STARLINGS_CUDA
namespace Starlings.Runtime.Cuda;
#else
namespace Starlings.Runtime.Rocm;
#endif

/// <summary>Single-device dense HT4 decoder. Create, drive and dispose on one dedicated thread.</summary>
public sealed class DenseSession : IDisposable
{
    private const int Chunk = 32;
    private const int Splits = 8;
    private readonly DeviceSession _device;
    private readonly int _owner = Environment.CurrentManagedThreadId;
    private readonly nint _embed, _norm, _heads, _attention, _swiglu, _logits;
    private readonly DeviceSpan _tokens, _embedding, _output, _final, _frequencies;
    private readonly DeviceSpan _state, _input, _q, _k, _v, _scores, _mixed, _residual;
    private readonly DeviceSpan _gate, _up, _rotated, _partial, _result;
    private readonly Layer[] _layers;
    private bool _disposed;

    private sealed record Layer(DeviceSpan Before, DeviceSpan After, DeviceSpan Keys, DeviceSpan Values,
        DeviceSpan QueryNorm, DeviceSpan KeyNorm, DeviceSpan QueryBias, DeviceSpan KeyBias, DeviceSpan ValueBias,
        Ht4Matrix Query, Ht4Matrix Key, Ht4Matrix Value, Ht4Matrix Output,
        Ht4Matrix Gate, Ht4Matrix Up, Ht4Matrix Down);

    [StructLayout(LayoutKind.Sequential)]
    private struct Step
    {
        internal nint A, B, C, D, E, F;
        internal int Hidden, Heads, Kv, Dim, Position, Capacity, Rows, Vocabulary;
        internal float Epsilon;
    }

    /// <summary>Validated model geometry and end tokens.</summary>
    public DenseProfile Profile { get; }

    /// <summary>Allocated context length including generated tokens.</summary>
    public int Capacity { get; }

    /// <summary>Number of tokens in the current KV cache.</summary>
    public int Position { get; private set; }

    /// <summary>Loads an immutable converted bundle, optionally pinned by the SHA-256 of ht4.json.
    /// A zero capacity chooses the smaller of the model context and 4096.</summary>
    public DenseSession(string directory, int capacity = 0, string? manifestSha256 = null)
    {
        Profile = DenseBundle.Open(directory, manifestSha256).Profile;
        var p = Profile;
        Capacity = capacity == 0 ? Math.Min(p.Context, 4096) : capacity;
        if (Capacity < 1 || Capacity > Math.Min(p.Context, 65536))
        {
            throw new ArgumentOutOfRangeException(nameof(capacity));
        }

        using var file = new HgnFile(Path.Combine(directory, DenseBundle.Model));
        p.ValidateLayout(file);
        _device = new DeviceSession(dense: true);
        try
        {
            _embed = _device.Lookup("dense_embed");
            _norm = _device.Lookup("dense_norm");
            _heads = _device.Lookup("dense_heads");
            _attention = _device.Lookup("dense_attention");
            _swiglu = _device.Lookup("dense_swiglu");
            _logits = _device.Lookup("dense_logits");

            _embedding = Load("model.embed_tokens.weight");
            _output = p.Tied ? _embedding : Load("lm_head.weight");
            _final = Load("model.norm.weight");
            _frequencies = Float(p.HeadSize / 2);
            _device.Upload<float>(_frequencies, Frequencies(p));

            int h = Pad(p.Hidden), f = Pad(p.Intermediate), q = Pad(p.Heads * p.HeadSize);
            int kv = p.KvHeads * p.HeadSize;
            int width = Math.Max(Math.Max(h, f), q);
            _tokens = _device.Allocate(Chunk, DType.I32);
            _state = Float(Chunk * h);
            _input = Float(Chunk * h);
            _q = Float(Chunk * q);
            _k = Float(Chunk * Pad(kv));
            _v = Float(Chunk * Pad(kv));
            _scores = Float((long)Chunk * p.Heads * Capacity);
            _mixed = Float(Chunk * q);
            _residual = Float(Chunk * h);
            _gate = Float(Chunk * f);
            _up = Float(Chunk * f);
            _rotated = Float(Chunk * width);
            _partial = Float(Chunk * width * Splits);
            _result = Float(p.Vocabulary);
            _layers = new Layer[p.Layers];
            for (int i = 0; i < p.Layers; i++)
            {
                string root = FormattableString.Invariant($"model.layers.{i}.");
                string a = root + "self_attn.";
                DeviceSpan Bias(string part) => p.Family == "qwen2" ? Load(a + part + "_proj.bias") : default;
                DeviceSpan Norm(string part) => p.Family == "qwen3" ? Load(a + part + "_norm.weight") : default;
                Ht4Matrix Projection(string part) => _device.LoadHt4(file, root + part + "_proj");
                _layers[i] = new(Load(root + "input_layernorm.weight"), Load(root + "post_attention_layernorm.weight"),
                    Float((long)Capacity * kv), Float((long)Capacity * kv), Norm("q"), Norm("k"), Bias("q"), Bias("k"), Bias("v"),
                    Projection("self_attn.q"), Projection("self_attn.k"), Projection("self_attn.v"), Projection("self_attn.o"),
                    Projection("mlp.gate"), Projection("mlp.up"), Projection("mlp.down"));
            }
        }
        catch
        {
            _device.Dispose();
            throw;
        }

        DeviceSpan Float(long size) => _device.Allocate((ulong)size, DType.F32);
        DeviceSpan Load(string name)
        {
            byte[] data = file.Read(name);
            var buffer = _device.Allocate((ulong)data.Length, DType.U8);
            _device.Upload<byte>(buffer, data);
            return buffer;
        }
    }

    private static float[] Frequencies(DenseProfile p)
    {
        var frequencies = new float[p.HeadSize / 2];
        for (int i = 0; i < frequencies.Length; i++)
        {
            double f = Math.Pow(p.Theta, -2.0 * i / p.HeadSize);
            double cycles = p.OriginalContext * f / (2 * Math.PI);
            double mix = Math.Clamp((cycles - p.LowFrequency) / (p.HighFrequency - p.LowFrequency), 0, 1);
            frequencies[i] = (float)(f * (mix + ((1 - mix) / p.RopeFactor)));
        }

        return frequencies;
    }

    private void Check()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_owner != Environment.CurrentManagedThreadId)
        {
            throw new InvalidOperationException("Use one dedicated thread per dense session.");
        }
    }

    /// <summary>Starts a new sequence. The attention mask excludes all previous cache rows.</summary>
    public void Reset()
    {
        Check();
        Position = 0;
    }

    /// <summary>Appends tokens and optionally writes the final next-token logits into a vocabulary-sized span.</summary>
    public void Forward(ReadOnlySpan<int> tokens, Span<float> logits, CancellationToken cancellationToken = default)
    {
        Check();
        if (tokens.IsEmpty || tokens.Length > Capacity - Position || (!logits.IsEmpty && logits.Length != Profile.Vocabulary))
        {
            throw new ArgumentException("Expected tokens within the remaining context and an empty or full logits span.");
        }

        foreach (int token in tokens)
        {
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((uint)token, (uint)Profile.Vocabulary, nameof(tokens));
        }

        while (!tokens.IsEmpty)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int rows = Math.Min(tokens.Length, Chunk);
            _device.Upload(_tokens, tokens[..rows]);
            tokens = tokens[rows..];
            Evaluate(rows, tokens.IsEmpty ? logits : []);
            Position += rows;
        }
    }

    private void Evaluate(int rows, Span<float> logits)
    {
        var p = Profile;
        Step Packet(DeviceSpan a, DeviceSpan b, DeviceSpan c, DeviceSpan d = default, DeviceSpan e = default) => new()
        {
            A = a.Address, B = b.Address, C = c.Address, D = d.Address, E = e.Address,
            Hidden = p.Hidden, Heads = p.Heads, Kv = p.KvHeads, Dim = p.HeadSize,
            Position = Position, Capacity = Capacity, Rows = rows, Vocabulary = p.Vocabulary, Epsilon = p.Epsilon,
        };
        void Project(Ht4Matrix matrix, DeviceSpan input, DeviceSpan output) =>
            _device.Project(matrix, input, output, _rotated, _partial, Splits, rows: rows);

        _device.Enqueue(_embed, (uint)(Pad(p.Hidden) + 255) / 256, (uint)rows, Packet(_embedding, _tokens, _state));
        DeviceSpan skip = default;
        foreach (var layer in _layers)
        {
            _device.Enqueue(_norm, (uint)rows, 1, Packet(_state, layer.Before, _input, skip));
            Project(layer.Query, _input, _q);
            Project(layer.Key, _input, _k);
            Project(layer.Value, _input, _v);
            _device.Enqueue(_heads, (uint)p.Heads, (uint)rows, Packet(_q, layer.QueryBias, layer.QueryNorm, _frequencies));
            _device.Enqueue(_heads, (uint)p.KvHeads, (uint)rows, Packet(_k, layer.KeyBias, layer.KeyNorm, _frequencies, layer.Keys));
            _device.Enqueue(_heads, (uint)p.KvHeads, (uint)rows, Packet(_v, layer.ValueBias, default, default, layer.Values));
            _device.Enqueue(_attention, (uint)p.Heads, (uint)rows, Packet(_q, layer.Keys, layer.Values, _mixed, _scores));
            Project(layer.Output, _mixed, _residual);
            _device.Enqueue(_norm, (uint)rows, 1, Packet(_state, layer.After, _input, _residual));
            Project(layer.Gate, _input, _gate);
            Project(layer.Up, _input, _up);
            var activation = Packet(_gate, _up, default);
            activation.Hidden = p.Intermediate;
            _device.Enqueue(_swiglu, (uint)((rows * Pad(p.Intermediate)) + 255) / 256, 1, activation);
            Project(layer.Down, _gate, _residual);
            skip = _residual;
        }

        if (!logits.IsEmpty)
        {
            _device.Enqueue(_norm, (uint)rows, 1, Packet(_state, _final, _input, _residual));
            _device.Enqueue(_logits, (uint)(p.Vocabulary + 7) / 8, 1, Packet(_input, _output, _result));
            _device.Download(_result, logits);
            foreach (float x in logits)
            {
                if (!float.IsFinite(x))
                {
                    throw new InvalidDataException("Non-finite dense logits.");
                }
            }
        }
    }

    /// <summary>Greedy continuation from a new sequence, excluding prompt and end tokens.</summary>
    public int[] Generate(ReadOnlySpan<int> prompt, int maxTokens, CancellationToken cancellationToken = default)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxTokens);
        if (prompt.IsEmpty || prompt.Length > Capacity - maxTokens)
        {
            throw new ArgumentException("Prompt and response must fit in the context.", nameof(prompt));
        }

        Reset();
        var logits = new float[Profile.Vocabulary];
        var output = new int[maxTokens];
        for (int i = 0; i < maxTokens; i++)
        {
            Forward(i == 0 ? prompt : output.AsSpan(i - 1, 1), logits, cancellationToken);
            int token = Array.IndexOf(logits, logits.Max());
            if (Profile.StopIds.Contains(token))
            {
                return output[..i];
            }

            output[i] = token;
        }

        return output;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (!_disposed)
        {
            Check();
            _device.Dispose();
            _disposed = true;
        }
    }
}
