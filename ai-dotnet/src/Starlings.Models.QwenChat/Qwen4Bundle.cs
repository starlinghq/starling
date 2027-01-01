using Starlings.Acquisition;

namespace Starlings.Models.QwenChat;

/// <summary>
/// A pinned Qwen4-35B-A3B distribution for an external runtime. These are acquisition
/// profiles only. The Qwen2.5/3 tokenizer, template and ONNX runtime do not apply.
/// </summary>
public sealed class Qwen4Bundle
{
    private Qwen4Bundle(string variant, string runtime, string entryPoint, params string[] routes)
    {
        Id = "qwen4-35b-a3b-" + variant;
        Runtime = runtime;
        Routes = Array.AsReadOnly(routes);
        using var stream = typeof(Qwen4Bundle).Assembly.GetManifestResourceStream(Id + ".checkpoint.lock.json")
            ?? throw new InvalidDataException($"Missing Qwen4 asset lock for {Id}.");
        using var reader = new StreamReader(stream);
        Lock = ModelAssetLock.Parse(reader.ReadToEnd());
        EntryPoint = Lock.GetFile(entryPoint);
    }

    /// <summary>Stable distribution identifier, distinct from a server's chat route.</summary>
    public string Id { get; }

    /// <summary>External runtime or file format. GGUF requires a Qwen4-capable loader.</summary>
    public string Runtime { get; }

    /// <summary>Known chat aliases. A server can override these at deployment.</summary>
    public IReadOnlyList<string> Routes { get; }

    /// <summary>All files needed for this distribution, including companion shards.</summary>
    public ModelAssetLock Lock { get; }

    /// <summary>Main weights file. Its size excludes other shards and runtime memory.</summary>
    public ModelAssetFile EntryPoint { get; }

    /// <summary>All available bundles. Reading this collection does no network or disk acquisition.</summary>
    public static IReadOnlyList<Qwen4Bundle> All { get; } = Array.AsReadOnly<Qwen4Bundle>(
    [
        Frost("3"),
        Frost("3.5"),
        Frost("4"),
        new("ht4-abliterated", "Halogen", "qwen4-35b-a3b-abliterated.hgn",
            "qwen4-abliterated", "qwen4-fast", "qwen4-reason", "qwen4-deep"),
        Gguf("ud-q6-k-xl", "UD-Q6_K_XL", 2),
        Gguf("q8-0", "Q8_0", 2),
        Gguf("bf16", "BF16", 3),
    ]);

    /// <summary>Looks up an exact distribution id. Unknown ids never select a fallback.</summary>
    public static Qwen4Bundle FromId(string id) =>
        All.FirstOrDefault(b => b.Id == id) ?? throw new ArgumentException("Unknown Qwen4 bundle.", nameof(id));

    private static Qwen4Bundle Frost(string version) =>
        new($"frost{version}", "Tundra", $"Qwen4-35B-A3B-FROST{version}-00001-of-00002.gguf",
            $"qwen4-35b-a3b-frost{version}");

    private static Qwen4Bundle Gguf(string variant, string quantization, int shards) =>
        new(variant, "GGUF", FormattableString.Invariant(
            $"{quantization}/Qwen4-35B-A3B-{quantization}-00001-of-{shards:D5}.gguf"));
}
