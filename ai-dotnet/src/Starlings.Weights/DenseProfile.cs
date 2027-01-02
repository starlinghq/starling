using System.Collections.Immutable;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Starlings.Weights;

/// <summary>Logical dimensions and position encoding of a dense HT4 decoder.</summary>
public sealed record DenseProfile(string Family, int Layers, int Hidden, int Intermediate, int Heads,
    int KvHeads, int HeadSize, int Vocabulary, int Context, float Epsilon, double Theta,
    bool Tied, ImmutableArray<int> StopIds, double RopeFactor = 1, int OriginalContext = 0,
    double LowFrequency = 1, double HighFrequency = 4)
{
    /// <summary>Physical width in the H128 projection layout.</summary>
    public static int Pad(int width) => checked(width + 127) & ~127;

    /// <summary>Rejects unsupported geometries before allocating buffers or launching kernels.</summary>
    public void Validate()
    {
        bool gemma = Gemma4Unified.IsGemma(Family);
        if ((gemma ? this != Gemma4Unified.Profile(Family == Gemma4Unified.Group32, StopIds) :
            Family is not ("llama" or "qwen2" or "qwen3")) || Layers is < 1 or > 256 ||
            Hidden is < 2 or > 16384 || Hidden % 2 != 0 || Intermediate is < 1 or > 65536 ||
            Heads is < 1 or > 256 || KvHeads < 1 || Heads % KvHeads != 0 ||
            HeadSize is < 2 or > 256 || HeadSize % 2 != 0 || Vocabulary is < 2 or > 524288 ||
            Context is < 2 or > 16777216 || !(Epsilon is > 0 and <= 1) || !(Theta is >= 1 and <= 1e12) ||
            !(RopeFactor is >= 1 and <= 1024) || OriginalContext is < 0 or > 16777216 ||
            (RopeFactor != 1 && OriginalContext == 0) || !(LowFrequency > 0 && HighFrequency > LowFrequency && HighFrequency <= 1024) ||
            StopIds.IsDefaultOrEmpty || StopIds.Any(t => (uint)t >= Vocabulary) ||
            (long)Hidden * Vocabulary > Array.MaxLength / 2)
        {
            throw new InvalidDataException("Unsupported dense HT4 configuration.");
        }
    }

    /// <summary>Required source tensors in deterministic conversion order.</summary>
    public IEnumerable<DenseTensor> Tensors()
    {
        Validate();
        yield return new("model.embed_tokens.weight", Vocabulary, Hidden);
        if (!Tied)
        {
            yield return new("lm_head.weight", Vocabulary, Hidden);
        }

        for (int i = 0; i < Layers; i++)
        {
            string root = FormattableString.Invariant($"model.layers.{i}.");
            string a = root + "self_attn.";
            yield return new(root + "input_layernorm.weight", Hidden);
            yield return new(root + "post_attention_layernorm.weight", Hidden);
            bool gemma = Gemma4Unified.IsGemma(Family);
            bool global = gemma && Gemma4Unified.Global(i);
            int head = global ? 512 : HeadSize;
            int kv = global ? 1 : KvHeads;
            if (gemma)
            {
                yield return new(root + "pre_feedforward_layernorm.weight", Hidden);
                yield return new(root + "post_feedforward_layernorm.weight", Hidden);
                yield return new(root + "layer_scalar", 1);
            }

            foreach (string part in new[] { "q", "k", "v" })
            {
                if (global && part == "v")
                {
                    continue;
                }

                int width = (part == "q" ? Heads : kv) * head;
                yield return new(a + part + "_proj.weight", width, Hidden, true);
                if (Family == "qwen2")
                {
                    yield return new(a + part + "_proj.bias", width);
                }

                if ((gemma || Family == "qwen3") && part != "v")
                {
                    yield return new(a + part + "_norm.weight", head);
                }
            }

            yield return new(a + "o_proj.weight", Hidden, Heads * head, true);
            yield return new(root + "mlp.gate_proj.weight", Intermediate, Hidden, true);
            yield return new(root + "mlp.up_proj.weight", Intermediate, Hidden, true);
            yield return new(root + "mlp.down_proj.weight", Hidden, Intermediate, true);
        }

        yield return new("model.norm.weight", Hidden);
        if (Gemma4Unified.IsGemma(Family))
        {
            foreach (var t in Gemma4Unified.Media())
            {
                yield return t;
            }
        }
    }

    /// <summary>Checks every name, scale, shape and codec against the execution plan.</summary>
    public void ValidateLayout(HgnFile file)
    {
        ArgumentNullException.ThrowIfNull(file);
        int expected = 0;
        void Require(string name, uint storage, params ReadOnlySpan<int> shape)
        {
            var t = file[name];
            if (t.Storage != storage || !t.Shape.AsSpan().SequenceEqual(shape))
            {
                throw new InvalidDataException($"Invalid dense layout for {name}.");
            }

            expected++;
        }

        foreach (var t in Tensors())
        {
            if (t.Quantized && Family == Gemma4Unified.Group32)
            {
                Require(t.Name, Gemma4Unified.PackedStorage, t.Rows, t.Columns);
                Require(t.Name + "_scale", 2, t.Rows, t.Columns / 32);
            }
            else if (t.Quantized)
            {
                Require(t.Name, 16, Pad(t.Rows), Pad(t.Columns));
                Require(t.Name[..^7] + ".suh", 2, Pad(t.Columns));
                Require(t.Name[..^7] + ".svh", 2, Pad(t.Rows));
            }
            else if (t.Columns == 0)
            {
                Require(t.Name, t.Rows == 1 ? 1u : 2u, t.Rows);
            }
            else
            {
                Require(t.Name, 2, t.Rows, t.Columns);
            }
        }

        if (file.Count != expected)
        {
            throw new InvalidDataException("Unexpected tensors in dense bundle.");
        }
    }
}

/// <summary>Source shape before padding. A zero column count indicates a vector.</summary>
public readonly record struct DenseTensor(string Name, int Rows, int Columns = 0, bool Quantized = false);

/// <summary>Versioned, local dense model lock. Pin the manifest digest separately when distributing bundles.</summary>
public sealed record DenseBundle(int Version, DenseProfile Profile, string ModelSha256,
    string TokenizerSha256, SortedDictionary<string, string> Sources)
{
    /// <summary>File name of the JSON manifest.</summary>
    public const string Manifest = "ht4.json";
    /// <summary>File name of the HGN model.</summary>
    public const string Model = "model.hgn";
    /// <summary>File name of the tokenizer.</summary>
    public const string Tokenizer = "tokenizer.json";

    private static readonly JsonSerializerOptions Options = new()
    {
        WriteIndented = true,
        UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow,
        AllowDuplicateProperties = false,
        RespectNullableAnnotations = true,
        RespectRequiredConstructorParameters = true,
    };

    /// <summary>Returns a lowercase digest of a local file.</summary>
    public static string Digest(string path)
    {
        using var stream = File.OpenRead(path);
        return Convert.ToHexStringLower(SHA256.HashData(stream));
    }

    /// <summary>Writes the manifest after all assets are in place.</summary>
    public void Save(string directory) =>
        File.WriteAllBytes(Path.Combine(directory, Manifest), JsonSerializer.SerializeToUtf8Bytes(this, Options));

    /// <summary>Verifies the manifest, tokenizer, model digest and HGN directory on immutable local storage.</summary>
    public static DenseBundle Open(string directory, string? manifestSha256 = null)
    {
        string path = Path.Combine(directory, Manifest);
        if (new FileInfo(path).Length > 4 << 20)
        {
            throw new InvalidDataException("Oversized HT4 manifest.");
        }

        byte[] bytes = File.ReadAllBytes(path);
        if (manifestSha256 != null && Convert.ToHexStringLower(SHA256.HashData(bytes)) != manifestSha256)
        {
            throw new InvalidDataException("HT4 manifest digest mismatch.");
        }

        var bundle = JsonSerializer.Deserialize<DenseBundle>(bytes, Options);
        if (bundle is not { Version: 1 } || bundle.Sources.Count == 0 ||
            Digest(Path.Combine(directory, Tokenizer)) != bundle.TokenizerSha256 ||
            Digest(Path.Combine(directory, Model)) != bundle.ModelSha256)
        {
            throw new InvalidDataException("Invalid HT4 bundle version or asset digest.");
        }

        using var file = new HgnFile(Path.Combine(directory, Model));
        bundle.Profile.ValidateLayout(file);
        return bundle;
    }
}
