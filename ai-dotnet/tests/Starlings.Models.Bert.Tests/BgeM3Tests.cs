using Starlings.Acquisition;
using Starlings.Runtime.Onnx;

namespace Starlings.Models.Bert.Tests;

public sealed class BgeM3Tests
{
    private const int Width = 1024;

    private static BertInput Row(params long[] ids) =>
        new(ids, ids.Select(id => id == 1 ? 0L : 1L).ToArray(), new long[ids.Length]);

    [Fact]
    public void HeadsAreOptInAndDenseContractIsUnchanged()
    {
        var dense = BertModelProfile.BuiltIn("bge-m3");
        Assert.Equal(("token_embeddings", "cls", "l2", Width, 8192),
            (dense.OutputName, dense.Pooling, dense.Normalize, dense.HiddenSize, dense.MaxTokens));
        Assert.Equal(["onnx/model.onnx", "onnx/model.onnx_data", "tokenizer.json"],
            dense.RuntimeLock.Files.Select(f => f.Path).Order(StringComparer.Ordinal));
        var heads = BgeM3Embedder.GraphLock();
        Assert.Equal(dense.SourceLock.Revision, heads.Revision);
        Assert.Equal(dense.SourceLock.Repository, heads.Repository);
        Assert.Equal(["sparse.onnx", "colbert.onnx"], heads.Files.Select(f => f.Path));
        var capabilities = BertCapabilities.ProfileCapabilities[dense.Id].Capabilities;
        Assert.Equal(CapabilityStatus.Experimental, capabilities["sparse"]);
        Assert.Equal(CapabilityStatus.Experimental, capabilities["multi_vector"]);
        Assert.True(typeof(IMultiVectorEmbedder).IsAssignableFrom(typeof(BgeM3Embedder)));
    }

    [Fact]
    public void InvalidLocalGraphsFailBeforeOpeningEncoder()
    {
        var directory = Directory.CreateTempSubdirectory();
        try
        {
            Assert.Throws<ModelAssetMissingException>(() => BgeM3Embedder.Create("missing", directory.FullName));
            foreach (var file in BgeM3Embedder.GraphLock().Files)
            {
                using var stream = File.Create(Path.Combine(directory.FullName, file.Path));
                stream.SetLength(file.Size);
            }

            Assert.Throws<ModelAssetIntegrityException>(() => BgeM3Embedder.Create("missing", directory.FullName));
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    [Fact]
    public void OnlyExpectedDynamicProjectionSignaturesAreAccepted()
    {
        var input = new OnnxTensorInfo("token_embeddings", "Float", [-1, -1, Width], ["b", "s", ""]);
        var output = input with { Name = "sparse_weights", Dimensions = [-1, -1, 1] };
        BgeM3Embedder.ValidateHead([input], [output], output.Name, 1);
        foreach (var bad in new[] { input, output with { Dimensions = [-1, 1] }, output with { Dimensions = [1, -1, 1] },
            output with { ElementType = "Float16" }, output with { Name = "logits" } })
        {
            Assert.Throws<NotSupportedException>(() => BgeM3Embedder.ValidateHead([input], [bad], output.Name, 1));
        }
    }

    [Fact]
    public void LexicalMaxIsPositivePerIdAndExcludesOnlyTheFourSpecialIdsAndPadding()
    {
        var input = Row(0, 20, 9, 20, 20, 3, 250001, 4, 7, 2, 1);
        var weights = BgeM3Embedder.Lexical(input, [10, 1, 2, 5, 3, 10, 4, 0, -2, 10, 10]);
        Assert.Equal([9, 20, 250001], weights.Keys);
        Assert.Equal([2f, 5f, 4f], weights.Values);
        Assert.Empty(BgeM3Embedder.Lexical(Row(0, 2), [1, 1]));
    }

    [Fact]
    public void DropsFirstPositionAndPaddingButRetainsUnknownPunctuationAndEosInOrder()
    {
        var input = Row(0, 3, 4, 2, 1, 1);
        var values = new float[input.Length * Width];
        values[0] = 100;
        values[Width] = -3;
        values[Width + 1] = 4;
        values[2 * Width + 2] = -2;
        values[3 * Width + 3] = 2;
        values[4 * Width] = 100;
        var matrix = BgeM3Embedder.Vectors(input, values);
        Assert.Equal((3, Width), (matrix.TokenCount, matrix.Dimension));
        Assert.Equal(-0.6f, matrix.GetVector(0)[0]);
        Assert.Equal(0.8f, matrix.GetVector(0)[1]);
        Assert.Equal(-1f, matrix.GetVector(1)[2]);
        Assert.Equal(1f, matrix.GetVector(2)[3]);
        Assert.Equal(3f, MaxSim.Score(matrix, matrix, TestContext.Current.CancellationToken));
    }

    [Fact]
    public void EmptyTextRetainsEosAndZeroProjectionStaysFinite()
    {
        var matrix = BgeM3Embedder.Vectors(Row(0, 2), new float[2 * Width]);
        Assert.Equal(1, matrix.TokenCount);
        Assert.Equal(0f, MaxSim.Score(matrix, matrix, TestContext.Current.CancellationToken));
    }

    [Fact]
    public void RejectsPartialOrNonFiniteRowsIncludingMaskedValues()
    {
        var input = Row(0, 2, 1);
        Assert.Throws<InvalidDataException>(() => BgeM3Embedder.Lexical(input, [0f, 1f]));
        Assert.Throws<InvalidDataException>(() => BgeM3Embedder.Vectors(input, new float[Width]));
        foreach (var bad in new[] { float.NaN, float.PositiveInfinity, float.NegativeInfinity })
        {
            var values = new float[3 * Width];
            values[^1] = bad;
            Assert.Throws<InvalidDataException>(() => BgeM3Embedder.Vectors(input, values));
            Assert.Throws<InvalidDataException>(() => BgeM3Embedder.Lexical(input, [0f, 0f, bad]));
        }
    }
}
