using System.Collections.Immutable;

namespace Starlings.Weights;

/// <summary>Geometry of Google's 12B unified decoder. Global layers share the K/V projection,
/// but use different normalization and rotation for the resulting keys and values.</summary>
public static class Gemma4Unified
{
    /// <summary>Gemma 4 Unified with HT4 decoder projections.</summary>
    public const string Family = "gemma4_unified";
    /// <summary>Same architecture with symmetric group-32 integer projections from compressed-tensors.</summary>
    public const string Group32 = "gemma4_unified_w4a16";
    /// <summary>Number of recent positions used in a sliding attention layer.</summary>
    public const int Window = 1024;
    /// <summary>HGN storage identifier for group-32 signed int4, low nibble first, offset by eight.</summary>
    public const uint PackedStorage = 17;

    /// <summary>Whether this is a unified 12B profile.</summary>
    public static bool IsGemma(string family) => family is Family or Group32;

    /// <summary>Global attention follows every five local attention layers.</summary>
    public static bool Global(int layer) => layer % 6 == 5;

    /// <summary>The primary dimensions describe local layers. Global layers have one 512-wide KV head.</summary>
    public static DenseProfile Profile(bool group32, ImmutableArray<int> stopIds) =>
        new(group32 ? Group32 : Family, 48, 3840, 15360, 16, 8, 256, 262144, 262144, 1e-6f,
            10000, true, stopIds);

    internal static IEnumerable<DenseTensor> Media()
    {
        yield return new("model.embed_audio.embedding_projection.weight", 3840, 640);
        yield return new("model.embed_vision.embedding_projection.weight", 3840, 3840);
        const string Prefix = "model.vision_embedder.";
        yield return new(Prefix + "patch_dense.weight", 3840, 6912);
        yield return new(Prefix + "patch_dense.bias", 3840);
        foreach (string part in new[] { "patch_ln1", "patch_ln2", "pos_norm" })
        {
            int width = part == "patch_ln1" ? 6912 : 3840;
            yield return new(Prefix + part + ".weight", width);
            yield return new(Prefix + part + ".bias", width);
        }

        // Flatten the [1120, 2, 3840] coordinate lookup without changing row order.
        yield return new(Prefix + "pos_embedding", 2240, 3840);
    }
}
