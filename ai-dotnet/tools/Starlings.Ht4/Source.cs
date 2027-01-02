using System.Collections.Immutable;
using System.Runtime.InteropServices;
using System.Text.Json;
using Starlings.Weights;

namespace Starlings.Ht4;

internal sealed class Source
{
    private sealed record Entry(string File, long Offset, long Length, string Dtype, int[] Shape);
    private readonly Dictionary<string, Entry> _entries = new(StringComparer.Ordinal);
    private readonly string _root;
    private static readonly JsonDocumentOptions Options = new() { AllowDuplicateProperties = false };
    internal SortedDictionary<string, string> Hashes { get; } = new(StringComparer.Ordinal);
    internal DenseProfile Profile { get; }

    internal Source(string root)
    {
        _root = root;
        string config = Track("config.json");
        var c = JsonElement.Parse(File.ReadAllBytes(config), Options);
        int Number(string name) => c.GetProperty(name).GetInt32();
        bool Flag(string name) => c.TryGetProperty(name, out var item) && item.GetBoolean();
        bool Exists(string name) => c.TryGetProperty(name, out var item) && item.ValueKind != JsonValueKind.Null;
        int heads = Number("num_attention_heads"), hidden = Number("hidden_size");
        string family = c.GetProperty("model_type").GetString()!;
        string? architecture = family switch
        {
            "llama" => "LlamaForCausalLM",
            "qwen2" => "Qwen2ForCausalLM",
            "qwen3" => "Qwen3ForCausalLM",
            _ => null,
        };
        if (architecture is null || heads <= 0 ||
            (Exists("architectures") && !c.GetProperty("architectures").EnumerateArray().Select(a => a.GetString()).SequenceEqual([architecture])) ||
            c.GetProperty("hidden_act").GetString() != "silu" || Flag("use_sliding_window") ||
            (Exists("sliding_window") && (!Exists("use_sliding_window") || Flag("use_sliding_window"))) ||
            Flag("mlp_bias") || Flag("rope_interleaved") || (family != "qwen2" && Flag("attention_bias")) ||
            Exists("quantization_config") || (Exists("rope_parameters") && Exists("rope_scaling")) ||
            (Exists("partial_rotary_factor") && c.GetProperty("partial_rotary_factor").GetDouble() != 1) ||
            (Exists("layer_types") && c.GetProperty("layer_types").EnumerateArray().Any(t => t.GetString() != "full_attention")) ||
            (!Exists("head_dim") && hidden % heads != 0))
        {
            throw new InvalidDataException("Expected unquantized dense Llama, Qwen2 or Qwen3 with full attention and SiLU.");
        }

        double factor = 1, low = 1, high = 4;
        int original = 0;
        double theta = Exists("rope_theta") ? c.GetProperty("rope_theta").GetDouble() : 10000;
        if (Exists("rope_scaling") || Exists("rope_parameters"))
        {
            var rope = c.GetProperty(Exists("rope_parameters") ? "rope_parameters" : "rope_scaling");
            if (rope.TryGetProperty("rope_theta", out var angle))
            {
                theta = angle.GetDouble();
            }

            if (rope.TryGetProperty("partial_rotary_factor", out var fraction) && fraction.GetDouble() != 1)
            {
                throw new InvalidDataException("Partial rotary embeddings are unsupported.");
            }

            string? type = rope.GetProperty("rope_type").GetString();
            if (type == "llama3")
            {
                factor = rope.GetProperty("factor").GetDouble();
                original = rope.GetProperty("original_max_position_embeddings").GetInt32();
                low = rope.GetProperty("low_freq_factor").GetDouble();
                high = rope.GetProperty("high_freq_factor").GetDouble();
            }
            else if (type != "default")
            {
                throw new InvalidDataException($"Unsupported RoPE scaling {type}.");
            }
        }

        var generation = File.Exists(Path.Combine(root, "generation_config.json"))
            ? JsonElement.Parse(File.ReadAllBytes(Track("generation_config.json")), Options) : c;
        var stop = generation.TryGetProperty("eos_token_id", out var item) && item.ValueKind != JsonValueKind.Null
            ? item : c.GetProperty("eos_token_id");
        ImmutableArray<int> stops = stop.ValueKind == JsonValueKind.Number ? [stop.GetInt32()] :
            [.. stop.EnumerateArray().Select(i => i.GetInt32()).Distinct()];
        Profile = new(family, Number("num_hidden_layers"), hidden, Number("intermediate_size"), heads,
            Exists("num_key_value_heads") ? Number("num_key_value_heads") : heads,
            Exists("head_dim") ? Number("head_dim") : hidden / heads, Number("vocab_size"),
            Number("max_position_embeddings"), c.GetProperty("rms_norm_eps").GetSingle(),
            theta,
            Flag("tie_word_embeddings"), stops, factor, original, low, high);
        Profile.Validate();
        Track(DenseBundle.Tokenizer);
        const string Index = "model.safetensors.index.json";
        if (File.Exists(Path.Combine(root, Index)))
        {
            var index = JsonElement.Parse(File.ReadAllBytes(Track(Index)), Options).GetProperty("weight_map");
            var map = index.EnumerateObject().ToDictionary(p => p.Name, p => p.Value.GetString()!, StringComparer.Ordinal);
            foreach (string file in map.Values.Distinct(StringComparer.Ordinal))
            {
                if (string.IsNullOrEmpty(file) || !file.EndsWith(".safetensors", StringComparison.Ordinal) ||
                    file.Contains('/') || file.Contains('\\') || file.Contains(':'))
                {
                    throw new InvalidDataException("Expected a local safetensors shard filename.");
                }

                AddShard(file);
            }

            if (_entries.Count != map.Count || map.Any(p => !_entries.TryGetValue(p.Key, out var e) || e.File != p.Value))
            {
                throw new InvalidDataException("Shard index does not match tensor headers.");
            }
        }
        else
        {
            AddShard("model.safetensors");
        }

        if (Profile.Tied && _entries.TryGetValue("lm_head.weight", out var a))
        {
            var b = _entries["model.embed_tokens.weight"];
            if (!a.Shape.SequenceEqual(b.Shape) || a.Dtype != b.Dtype || !Bytes(a).AsSpan().SequenceEqual(Bytes(b)))
            {
                throw new InvalidDataException("Tied head differs from token embedding.");
            }

            _entries.Remove("lm_head.weight");
        }

        var plan = Profile.Tensors().ToArray();
        foreach (var t in plan)
        {
            int[] shape = t.Columns == 0 ? [t.Rows] : [t.Rows, t.Columns];
            if (!_entries.TryGetValue(t.Name, out var e) || !e.Shape.SequenceEqual(shape))
            {
                throw new InvalidDataException($"Missing or misshaped tensor {t.Name}.");
            }
        }

        if (plan.Length != _entries.Count)
        {
            throw new InvalidDataException("Unmapped tensors in checkpoint.");
        }
    }

    private string Track(string name)
    {
        string path = Path.Combine(_root, name);
        Hashes.Add(name, DenseBundle.Digest(path));
        return path;
    }

    private void AddShard(string name)
    {
        using var stream = File.OpenRead(Track(name));
        using var reader = new BinaryReader(stream);
        long bytes = reader.ReadInt64();
        if (bytes is <= 0 or > 100_000_000 || bytes > stream.Length - 8)
        {
            throw new InvalidDataException("Invalid safetensors header extent.");
        }

        var header = JsonElement.Parse(reader.ReadBytes((int)bytes), Options);
        var entries = new List<Entry>();
        foreach (var p in header.EnumerateObject())
        {
            if (p.NameEquals("__metadata__"))
            {
                continue;
            }

            string dtype = p.Value.GetProperty("dtype").GetString()!;
            int size = dtype switch
            {
                "F32" => 4,
                "F16" or "BF16" => 2,
                _ => throw new InvalidDataException($"Unsupported source dtype {dtype}."),
            };
            var shape = p.Value.GetProperty("shape").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            var offsets = p.Value.GetProperty("data_offsets");
            long offset = offsets[0].GetInt64();
            long length = shape.Aggregate((long)size, (a, b) => checked(a * b));
            if (shape.Length is < 1 or > 2 || shape.Any(i => i <= 0) || offsets.GetArrayLength() != 2 ||
                offset < 0 || length > Array.MaxLength || offsets[1].GetInt64() != checked(offset + length))
            {
                throw new InvalidDataException($"Invalid source tensor {p.Name}.");
            }

            var e = new Entry(name, checked(8 + bytes + offset), length, dtype, shape);
            _entries.Add(p.Name, e);
            entries.Add(e);
        }

        long end = 8 + bytes;
        foreach (var e in entries.OrderBy(t => t.Offset))
        {
            if (e.Offset != end)
            {
                throw new InvalidDataException($"Gap or overlap in shard {name}.");
            }

            end = checked(end + e.Length);
        }

        if (end != stream.Length)
        {
            throw new InvalidDataException($"Wrong shard length for {name}.");
        }
    }

    private byte[] Bytes(Entry e)
    {
        using var file = File.OpenRead(Path.Combine(_root, e.File));
        file.Position = e.Offset;
        byte[] bytes = GC.AllocateUninitializedArray<byte>((int)e.Length);
        file.ReadExactly(bytes);
        return bytes;
    }

    internal float[] Read(string name)
    {
        var e = _entries[name];
        byte[] bytes = Bytes(e);
        if (e.Dtype == "F32")
        {
            return MemoryMarshal.Cast<byte, float>(bytes).ToArray();
        }

        var words = MemoryMarshal.Cast<byte, ushort>(bytes);
        var result = new float[words.Length];
        for (int i = 0; i < words.Length; i++)
        {
            result[i] = e.Dtype == "BF16" ? BitConverter.Int32BitsToSingle(words[i] << 16) :
                (float)BitConverter.UInt16BitsToHalf(words[i]);
        }

        return result;
    }
}
