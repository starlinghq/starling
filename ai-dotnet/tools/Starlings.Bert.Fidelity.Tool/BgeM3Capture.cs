using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using Starlings.Models;
using Starlings.Models.Bert;
using Starlings.Runtime.Onnx;

internal static class BgeM3Capture
{
    public static int Run(string snapshot, string heads, string input, string directory)
    {
        byte[] bytes = File.ReadAllBytes(input);
        using var reference = JsonDocument.Parse(bytes);
        var root = reference.RootElement;
        var rows = root.GetProperty("cases").EnumerateArray().ToArray();
        if (root.GetProperty("path").GetString() != "reference" || rows.Length < 2)
        {
            throw new InvalidDataException("Expected BGE-M3 framework reference inputs.");
        }

        VerifyEmbedded("profile.json", "Starlings.Models.Bert.Profiles.bge-m3.json");
        VerifyEmbedded("graphs.lock.json", "Starlings.Models.Bert.BgeM3Heads.json");
        var texts = rows.Select(row => row.GetProperty("text").GetString()!).ToArray();
        var supplied = rows.Select(row => new BertInput(Read(row, "ids"), Read(row, "mask"), Read(row, "types"))).ToArray();
        using var model = BgeM3Embedder.Create(snapshot, heads, maxBatchSize: 3, sortByLength: true);
        var tokens = texts.Select(model.Tokenize).ToArray();
        var counts = new int[rows.Length];
        var lexicalCounts = new int[rows.Length];
        var queryCounts = new int[1];
        var query = model.EmbedQueries([texts[0]], queryCounts)[0];
        var documents = model.EmbedDocuments(texts, counts);
        var sparse = model.EmbedSparse(texts, lexicalCounts);
        if (!counts.SequenceEqual(lexicalCounts) || queryCounts[0] != counts[0])
        {
            throw new InvalidDataException("Token counts disagree between adapters.");
        }

        Directory.CreateDirectory(directory);
        Write("dotnet-text", tokens, counts, documents, sparse, query);
        var matrices = model.EmbedTokens(supplied);
        Write("dotnet-ids", supplied, supplied.Select(i => i.Length).ToArray(), matrices,
            model.EmbedSparseTokens(supplied), matrices[0]);
        return 0;

        void VerifyEmbedded(string key, string resource)
        {
            using var stream = typeof(BgeM3Embedder).Assembly.GetManifestResourceStream(resource)
                ?? throw new InvalidDataException($"Missing embedded {key}.");
            if (root.GetProperty("identity").GetProperty(key).GetString() != Convert.ToHexStringLower(SHA256.HashData(stream)))
            {
                throw new InvalidDataException($"Reference and BERT assembly disagree on {key}.");
            }
        }

        static long[] Read(JsonElement row, string key) =>
            row.GetProperty(key).EnumerateArray().Select(value => value.GetInt64()).ToArray();

        void Write(string path, BertInput[] inputs, int[] lengths, MultiVectorEmbedding[] vectors,
            IReadOnlyDictionary<int, float>[] weights, MultiVectorEmbedding first)
        {
            using var stream = new FileStream(Path.Combine(directory, path + ".json"), FileMode.CreateNew);
            JsonSerializer.Serialize(stream, new
            {
                path,
                identity = root.GetProperty("identity"),
                reference_sha256 = Convert.ToHexStringLower(SHA256.HashData(bytes)),
                environment = new
                {
                    dotnet = RuntimeInformation.FrameworkDescription, onnxruntime = OnnxRuntimeInfo.NativeVersion,
                    os = RuntimeInformation.OSDescription, arch = RuntimeInformation.ProcessArchitecture.ToString(),
                    provider = "CPUExecutionProvider", threads = 2, max_batch_size = 3, sorted = true,
                },
                cases = rows.Select((row, i) => new
                {
                    id = row.GetProperty("id").GetString(), text = texts[i],
                    ids = inputs[i].InputIds, mask = inputs[i].AttentionMask, types = inputs[i].TokenTypeIds,
                    count = lengths[i], sparse = weights[i], dimension = vectors[i].Dimension,
                    vectors = vectors[i].Values, maxsim = MaxSim.Score(first, vectors[i]),
                }),
            });
        }
    }
}
