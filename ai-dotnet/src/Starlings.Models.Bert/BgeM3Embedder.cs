using System.Collections.ObjectModel;
using Microsoft.ML.OnnxRuntime;
using Starlings.Acquisition;
using Starlings.Runtime.Onnx;

namespace Starlings.Models.Bert;

/// <summary>
/// Experimental BGE-M3 lexical and late-interaction encodings. Queries and documents use the same
/// XLM-R processing without prompts. Each call runs the encoder and just the requested projection.
/// For dense CLS embeddings use <see cref="BertTextEmbedder"/>.
/// </summary>
public sealed class BgeM3Embedder : IMultiVectorEmbedder, IDisposable
{
    private const int Width = 1024;
    private readonly BertSession _encoder;
    private readonly OnnxModelSession _sparse;
    private readonly OnnxModelSession _colbert;
    private readonly int _maxBatchSize;
    private readonly int? _maxBatchTokens;
    private readonly bool _sortByLength;

    private BgeM3Embedder(BertSession encoder, OnnxModelSession sparse, OnnxModelSession colbert,
        int maxBatchSize, int? maxBatchTokens, bool sortByLength)
    {
        _encoder = encoder;
        _sparse = sparse;
        _colbert = colbert;
        _maxBatchSize = maxBatchSize;
        _maxBatchTokens = maxBatchTokens;
        _sortByLength = sortByLength;
    }

    internal static ModelAssetLock GraphLock()
    {
        using var stream = typeof(BgeM3Embedder).Assembly.GetManifestResourceStream("Starlings.Models.Bert.BgeM3Heads.json")
            ?? throw new InvalidOperationException("Missing BGE-M3 projection lock.");
        using var reader = new StreamReader(stream);
        return ModelAssetLock.Parse(reader.ReadToEnd());
    }

    /// <summary>
    /// Opens the built-in bge-m3 runtime snapshot and the two locally exported graphs in
    /// <paramref name="headsDirectory"/>. Both directories are checked against embedded SHA-256 locks.
    /// </summary>
    public static BgeM3Embedder Create(string snapshot, string headsDirectory, int threads = 2,
        int maxBatchSize = 8, int? maxBatchTokens = null, bool sortByLength = false)
    {
        var profile = BertModelProfile.BuiltIn("bge-m3");
        var graphLock = GraphLock();
        if (graphLock.Repository != profile.SourceLock.Repository || graphLock.Revision != profile.SourceLock.Revision)
        {
            throw new InvalidDataException("Projection source does not match BGE-M3.");
        }

        var files = ModelAssetStore.VerifyDirectory(graphLock, headsDirectory, CacheVerification.Sha256);
        var encoder = new BertSession(profile, snapshot, threads, maxBatchSize, maxBatchTokens, sortByLength);
        OnnxModelSession? sparse = null, colbert = null;
        try
        {
            sparse = Open("sparse.onnx");
            colbert = Open("colbert.onnx");
            ValidateHead(sparse.Inputs, sparse.Outputs, "sparse_weights", 1);
            ValidateHead(colbert.Inputs, colbert.Outputs, "colbert_projection", Width);
            return new BgeM3Embedder(encoder, sparse, colbert, maxBatchSize, maxBatchTokens, sortByLength);
        }
        catch
        {
            colbert?.Dispose();
            sparse?.Dispose();
            encoder.Dispose();
            throw;
        }

        OnnxModelSession Open(string file) => OnnxModelSession.Create(files.GetFilePath(file),
            BertSession.SessionOptions(threads, graphLock.GetFile(file).Sha256, files.GetVerifiedSha256(file)));
    }

    internal static void ValidateHead(IReadOnlyList<OnnxTensorInfo> inputs, IReadOnlyList<OnnxTensorInfo> outputs,
        string output, int size)
    {
        if (inputs.Count != 1 || outputs.Count != 1 || !Matches(inputs[0], "token_embeddings", Width)
            || !Matches(outputs[0], output, size))
        {
            throw new NotSupportedException($"Unexpected BGE-M3 {output} projection signature.");
        }

        static bool Matches(OnnxTensorInfo tensor, string name, int width) =>
            tensor.Name == name && tensor.ElementType == "Float" && tensor.Dimensions is [< 0, < 0, var d] && d == width;
    }

    /// <inheritdoc/>
    public int Dimension => Width;
    /// <inheritdoc/>
    public int MaxQueryTokens => _encoder.MaxTokens;
    /// <inheritdoc/>
    public int MaxDocumentTokens => _encoder.MaxTokens;
    /// <inheritdoc/>
    public int CountQueryTokens(string query) => _encoder.CountTokens(query);
    /// <inheritdoc/>
    public int CountDocumentTokens(string document) => _encoder.CountTokens(document);
    /// <inheritdoc/>
    public TokenLimitCheck ValidateQuery(string query) => new(CountQueryTokens(query), MaxQueryTokens);
    /// <inheritdoc/>
    public TokenLimitCheck ValidateDocument(string document) => new(CountDocumentTokens(document), MaxDocumentTokens);

    /// <summary>Applies the built-in tokenizer and right truncation, including CLS and EOS.</summary>
    public BertInput Tokenize(string text) => _encoder.Tokenize(text);

    /// <inheritdoc/>
    public MultiVectorEmbedding[] EmbedQueries(IReadOnlyList<string> queries, Span<int> tokenCounts,
        CancellationToken cancellationToken = default) => EmbedDocuments(queries, tokenCounts, cancellationToken);

    /// <inheritdoc/>
    public MultiVectorEmbedding[] EmbedDocuments(IReadOnlyList<string> documents, Span<int> tokenCounts,
        CancellationToken cancellationToken = default) =>
        Encode(documents, tokenCounts, EmbedTokens, cancellationToken);

    /// <summary>Returns positive maximum weights keyed by vocabulary id, excluding CLS, PAD, EOS and UNK.</summary>
    public IReadOnlyDictionary<int, float>[] EmbedSparse(IReadOnlyList<string> texts, Span<int> tokenCounts,
        CancellationToken cancellationToken = default) =>
        Encode(texts, tokenCounts, EmbedSparseTokens, cancellationToken);

    /// <summary>Projects visible positions after the first, including EOS, and L2-normalizes each vector.</summary>
    public MultiVectorEmbedding[] EmbedTokens(IReadOnlyList<BertInput> inputs, CancellationToken cancellationToken = default) =>
        Predict(inputs, _colbert, "colbert_projection", Width, Vectors, cancellationToken);

    /// <summary>Computes lexical weights from validated, optionally right-padded rows.</summary>
    public IReadOnlyDictionary<int, float>[] EmbedSparseTokens(IReadOnlyList<BertInput> inputs,
        CancellationToken cancellationToken = default) =>
        Predict(inputs, _sparse, "sparse_weights", 1, Lexical, cancellationToken);

    private T[] Encode<T>(IReadOnlyList<string> texts, Span<int> counts,
        Func<IReadOnlyList<BertInput>, CancellationToken, T[]> predict, CancellationToken token)
    {
        ArgumentNullException.ThrowIfNull(texts);
        if (counts.Length != texts.Count)
        {
            throw new ArgumentException("One token count is required per text.", nameof(counts));
        }

        var inputs = new BertInput[texts.Count];
        for (int i = 0; i < inputs.Length; i++)
        {
            token.ThrowIfCancellationRequested();
            inputs[i] = Tokenize(texts[i] ?? throw new ArgumentException($"Null text at index {i}.", nameof(texts)));
        }

        var result = predict(inputs, token);
        for (int i = 0; i < inputs.Length; i++)
        {
            counts[i] = inputs[i].Length;
        }

        return result;
    }

    private delegate T Decode<T>(BertInput input, ReadOnlySpan<float> output);

    private T[] Predict<T>(IReadOnlyList<BertInput> inputs, OnnxModelSession head, string name, int size,
        Decode<T> decode, CancellationToken token)
    {
        ObjectDisposedException.ThrowIf(_encoder.Session.IsDisposed, this);
        ArgumentNullException.ThrowIfNull(inputs);
        token.ThrowIfCancellationRequested();
        var profile = _encoder.Profile;
        foreach (var input in inputs)
        {
            BertSession.ValidateInput(input, profile.MaxTokens, profile.VocabularySize, profile.PadTokenId,
                profile.ClsTokenId, profile.SepTokenId);
            if (input.TokenTypeIds.Span.ContainsAnyExcept(0L))
            {
                throw new ArgumentException("BGE-M3 takes only segment zero.", nameof(inputs));
            }
        }

        var plan = BertSession.Plan(inputs, _maxBatchSize, _maxBatchTokens, _sortByLength);
        return BertSession.RunPlanned(inputs, plan, Run, token);

        T[] Run(BertInput[] chunk, int width)
        {
            int count = chunk.Length;
            long[] ids = new long[checked(count * width)], mask = new long[ids.Length];
            EncoderCore.PackRightPadded(chunk, Enumerable.Range(0, count).ToArray(), width, profile.PadTokenId,
                row => new EncoderRow(row.InputIds, row.AttentionMask, default), ids, mask, default);
            using var x = OrtValue.CreateTensorValueFromMemory(ids, [count, width]);
            using var m = OrtValue.CreateTensorValueFromMemory(mask, [count, width]);
            using var hidden = _encoder.Session.Run(["input_ids", "attention_mask"], [x, m], [profile.OutputName], token);
            CheckTensor(hidden[0], count, width, Width);
            using var projected = head.Run([profile.OutputName], [hidden[0]], [name], token);
            CheckTensor(projected[0], count, width, size);
            var values = projected[0].GetTensorDataAsSpan<float>();
            var results = new T[count];
            for (int i = 0; i < count; i++)
            {
                token.ThrowIfCancellationRequested();
                results[i] = decode(chunk[i], values.Slice(i * width * size, chunk[i].Length * size));
            }

            token.ThrowIfCancellationRequested();
            return results;
        }
    }

    private static void CheckTensor(OrtValue value, int count, int width, int size)
    {
        if (!value.GetTensorTypeAndShape().Shape.AsSpan().SequenceEqual([count, width, size]))
        {
            throw new InvalidDataException("Invalid BGE-M3 output shape.");
        }

        RequireFinite(value.GetTensorDataAsSpan<float>());
    }

    private static void RequireFinite(ReadOnlySpan<float> values)
    {
        foreach (float value in values)
        {
            if (!float.IsFinite(value))
            {
                throw new InvalidDataException("Non-finite BGE-M3 output.");
            }
        }
    }

    internal static IReadOnlyDictionary<int, float> Lexical(BertInput input, ReadOnlySpan<float> weights)
    {
        if (weights.Length != input.Length)
        {
            throw new InvalidDataException("Expected one sparse weight per position.");
        }

        RequireFinite(weights);
        var result = new SortedDictionary<int, float>();
        for (int i = 0; i < input.Length; i++)
        {
            int id = checked((int)input.InputIds.Span[i]);
            if (input.AttentionMask.Span[i] == 1 && id > 3 && weights[i] > result.GetValueOrDefault(id))
            {
                result[id] = weights[i];
            }
        }

        return new ReadOnlyDictionary<int, float>(result);
    }

    internal static MultiVectorEmbedding Vectors(BertInput input, ReadOnlySpan<float> values)
    {
        if (values.Length != checked(input.Length * Width))
        {
            throw new InvalidDataException("Expected one projection per position.");
        }

        RequireFinite(values);
        int visible = input.AttentionMask.Span.Count(1L);
        var output = new float[checked((visible - 1) * Width)];
        for (int i = 1; i < visible; i++)
        {
            var vector = values.Slice(i * Width, Width);
            double squared = 0;
            foreach (float v in vector)
            {
                squared += (double)v * v;
            }

            double divisor = Math.Max(Math.Sqrt(squared), 1e-12); // torch.nn.functional.normalize epsilon
            for (int d = 0; d < Width; d++)
            {
                output[(i - 1) * Width + d] = (float)(vector[d] / divisor);
            }
        }

        return new MultiVectorEmbedding(Width, output);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        _encoder.Dispose();
        _sparse.Dispose();
        _colbert.Dispose();
    }
}
