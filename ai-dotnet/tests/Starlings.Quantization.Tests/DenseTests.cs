using System.Runtime.InteropServices;
using System.Text.Json;
using Starlings.Weights;
using Converter = Starlings.Ht4.Converter;

namespace Starlings.Quantization.Tests;

public sealed class DenseTests : IDisposable
{
    private readonly string _root = Directory.CreateTempSubdirectory().FullName;
    private static readonly JsonSerializerOptions Snake = new() { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower };

    [Theory]
    [InlineData("llama", true, "F16")]
    [InlineData("qwen2", false, "F32")]
    [InlineData("qwen3", true, "BF16")]
    public void ConvertShardsTwiceAndRejectSubstitution(string family, bool tied, string dtype)
    {
        MakeSource(family, tied, dtype);
        string a = Path.Combine(_root, "a"), b = Path.Combine(_root, "b");
        Converter.Convert(_root, a);
        Converter.Convert(_root, b);
        string lockHash = DenseBundle.Digest(Path.Combine(a, DenseBundle.Manifest));
        var one = DenseBundle.Open(a, lockHash);
        Assert.Equal(family, one.Profile.Family);
        Assert.Equal(tied, one.Profile.Tied);
        Assert.Equal(one.ModelSha256, DenseBundle.Open(b, lockHash).ModelSha256);
        Assert.Equal(5, one.Sources.Count);
        Assert.Throws<InvalidOperationException>(() => Converter.Convert(_root, a));
        using (var file = new HgnFile(Path.Combine(a, DenseBundle.Model)))
        {
            file.Verify();
            var q = file["model.layers.0.self_attn.q_proj.weight"];
            Assert.Equal(Ht4.Codec, q.Codec);
            Assert.Equal([128, 128], q.Shape.AsSpan().ToArray());
            Assert.Equal(7, file.Tensors.Count(t => t.Storage == 16));
            Assert.Equal(1f, (float)MemoryMarshal.Cast<byte, Half>(file.Read("model.norm.weight"))[0]);
            Assert.Throws<InvalidDataException>(() => (one.Profile with { Hidden = 258 }).ValidateLayout(file));
        }

        Assert.Throws<InvalidDataException>(() => DenseBundle.Open(a, new string('0', 64)));
        File.AppendAllText(Path.Combine(a, DenseBundle.Tokenizer), " ");
        Assert.Throws<InvalidDataException>(() => new Runtime.Rocm.DenseSession(a));
        File.AppendAllText(Path.Combine(b, DenseBundle.Model), " ");
        Assert.Throws<InvalidDataException>(() => new Runtime.Cuda.DenseSession(b));
    }

    [Theory]
    [InlineData("architecture")]
    [InlineData("shard")]
    [InlineData("path")]
    [InlineData("nan")]
    [InlineData("rope")]
    [InlineData("shape")]
    public void InvalidInputLeavesNoBundle(string problem)
    {
        MakeSource("llama", true, "F32", problem);
        string output = Path.Combine(_root, "result");
        Assert.Throws<InvalidDataException>(() => Converter.Convert(_root, output));
        Assert.False(Directory.Exists(output));
        Assert.Empty(Directory.GetDirectories(_root));
    }

    [Fact]
    public void DecodePaddedProjectionInDeviceOrder()
    {
        const int N = 146, K = 134, Width = 256;
        var rng = new Random(71);
        var source = Enumerable.Range(0, N * K).Select(_ => rng.NextSingle() - 0.5f).ToArray();
        source.AsSpan(0, K).Clear();
        var projection = Ht4Encoder.Encode(source, N, K);
        Assert.Equal(Width * Width / 2, projection.Packed.Length);
        Assert.Equal((Half)0, projection.Right[0]);
        float[] rotated = new float[Width * Width];
        Span<float> tile = stackalloc float[256];
        for (int stream = 0; stream < projection.Packed.Length / 128; stream++)
        {
            Ht4.Decode(projection.Packed.AsSpan(stream * 128, 128), tile);
            for (int i = 0; i < tile.Length; i++)
            {
                int row = ((stream / 128) * 128) + ((stream % 8) * 16) + ((i / 8) % 16);
                int col = (((stream / 8) % 16) * 16) + ((i / 128) * 8) + (i % 8);
                rotated[(row * Width) + col] = tile[i];
            }
        }

        Ht4.Transform(rotated);
        var column = new float[Width];
        double sum = 0, error = 0;
        for (int j = 0; j < K; j++)
        {
            for (int i = 0; i < Width; i++)
            {
                column[i] = rotated[(i * Width) + j];
            }

            Ht4.Transform(column);
            for (int i = 0; i < N; i++)
            {
                double value = source[(i * K) + j];
                double diff = value - (column[i] * (float)projection.Left[j] * (float)projection.Right[i]);
                sum += value * value;
                error += diff * diff;
            }
        }

        Assert.InRange(Math.Sqrt(error / sum), 0, 0.15);
    }

    private void MakeSource(string family, bool tied, string dtype, string problem = "")
    {
        void Json(string file, object obj) =>
            File.WriteAllBytes(Path.Combine(_root, file), JsonSerializer.SerializeToUtf8Bytes(obj, Snake));

        Json("config.json", new
        {
            ModelType = problem == "architecture" ? "mixtral" : family,
            NumHiddenLayers = 1, HiddenSize = 12, NumAttentionHeads = 3, NumKeyValueHeads = 1,
            IntermediateSize = 20, HiddenAct = "silu", RmsNormEps = 0.00001f, VocabSize = 4,
            EosTokenId = 1, MaxPositionEmbeddings = 256, TieWordEmbeddings = tied,
            RopeScaling = problem == "rope" ? new { RopeType = "yarn" } : null,
        });
        File.WriteAllText(Path.Combine(_root, "tokenizer.json"),
            """{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordPiece","vocab":{"a":0,"[UNK]":1},"unk_token":"[UNK]"}}""");
        var profile = new DenseProfile(family, 1, 12, 20, 3, 1, 4, 4, 256, 1e-5f, 10000, tied, [1]);
        var map = new Dictionary<string, string>(StringComparer.Ordinal);
        int part = 0;
        foreach (var group in profile.Tensors().GroupBy(t => t.Quantized))
        {
            string file = FormattableString.Invariant($"part-{part++}.safetensors");
            var header = new Dictionary<string, object>(StringComparer.Ordinal);
            using var data = new MemoryStream();
            using var writer = new BinaryWriter(data);
            foreach (var t in group)
            {
                map.Add(t.Name, problem == "path" ? "../" + file : file);
                long start = data.Position;
                for (int i = 0; i < t.Rows * Math.Max(t.Columns, 1); i++)
                {
                    float value = i == 0 ? 1f : (i % 7) / 8f;
                    if (dtype == "F32")
                    {
                        writer.Write(problem == "nan" ? float.NaN : value);
                    }
                    else
                    {
                        writer.Write(dtype == "F16" ? BitConverter.HalfToUInt16Bits((Half)value)
                            : (ushort)(BitConverter.SingleToUInt32Bits(value) >> 16));
                    }
                }

                int[] shape = t.Columns == 0 ? [t.Rows] : [t.Rows, t.Columns];
                if (problem == "shape" && t.Quantized)
                {
                    Array.Reverse(shape);
                }

                header.Add(t.Name, new { dtype, shape, data_offsets = new[] { start, data.Position } });
            }

            using var output = new BinaryWriter(File.Create(Path.Combine(_root, file)));
            var bytes = JsonSerializer.SerializeToUtf8Bytes(header);
            output.Write((long)bytes.Length);
            output.Write(bytes);
            output.Write(data.ToArray());
            if (problem == "shard")
            {
                output.Write((byte)0);
            }
        }

        Json("model.safetensors.index.json", new { WeightMap = map });
    }

    public void Dispose() => Directory.Delete(_root, recursive: true);
}
