using Starlings.Models;

namespace Starlings.Models.Bert.Tests;

public sealed class MultiVectorTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    [Fact]
    public void MatrixCopiesItsInputAndExposesRowsInTokenOrder()
    {
        float[] values = [1, 2, 3, 4, 5, 6];
        var matrix = new MultiVectorEmbedding(2, values);
        values[0] = 100;
        Assert.Equal(2, matrix.Dimension);
        Assert.Equal(3, matrix.TokenCount);
        Assert.Equal(new float[] { 1, 2 }, matrix.GetVector(0).ToArray());
        Assert.Equal(new float[] { 5, 6 }, matrix.GetVector(2).ToArray());
        Assert.Equal(new float[] { 1, 2, 3, 4, 5, 6 }, matrix.Values.ToArray());
        Assert.Throws<ArgumentOutOfRangeException>(() => matrix.GetVector(-1).ToArray());
        Assert.Throws<ArgumentOutOfRangeException>(() => matrix.GetVector(3).ToArray());
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    public void MatrixRejectsInvalidDimensions(int dimension) =>
        Assert.Throws<ArgumentOutOfRangeException>(() => new MultiVectorEmbedding(dimension, []));

    [Fact]
    public void MatrixRejectsIncompleteRows() =>
        Assert.Throws<ArgumentException>(() => new MultiVectorEmbedding(2, [1, 2, 3]));

    [Theory]
    [InlineData(float.NaN)]
    [InlineData(float.PositiveInfinity)]
    [InlineData(float.NegativeInfinity)]
    public void MatrixRejectsNonFiniteValues(float value) =>
        Assert.Throws<ArgumentException>(() => new MultiVectorEmbedding(1, [value]));

    [Fact]
    public void ScoreSumsEachQueryTokensBestDocumentMatch()
    {
        var query = new MultiVectorEmbedding(2, [1, 0, 0, 1]);
        var document = new MultiVectorEmbedding(2, [1, 0, 0, 1, -1, -1]);
        // The two different document rows each contribute 1; the unrelated third row changes nothing.
        Assert.Equal(2f, MaxSim.Score(query, document, Ct));
        Assert.Equal(1f, MaxSim.Score(query, new MultiVectorEmbedding(2, [1, 0]), Ct));
    }

    [Fact]
    public void ScoreIsAsymmetricAndCountsEveryRetainedQueryVector()
    {
        var query = new MultiVectorEmbedding(2, [1, 0, 1, 0]);
        var document = new MultiVectorEmbedding(2, [1, 0]);
        Assert.Equal(2f, MaxSim.Score(query, document, Ct));
        Assert.Equal(1f, MaxSim.Score(document, query, Ct));
    }

    [Fact]
    public void NegativeDotProductsAreNotClampedToZero()
    {
        var query = new MultiVectorEmbedding(2, [1, 0, 0, 1]);
        var document = new MultiVectorEmbedding(2, [-1, -2, -3, -1]);
        Assert.Equal(-2f, MaxSim.Score(query, document, Ct));
    }

    [Fact]
    public void EmptyMatricesHaveExplicitScores()
    {
        var empty = new MultiVectorEmbedding(2, []);
        var row = new MultiVectorEmbedding(2, [1, 0]);
        Assert.Equal(0, empty.TokenCount);
        Assert.Equal(0f, MaxSim.Score(empty, row, Ct));
        Assert.Equal(0f, MaxSim.Score(empty, empty, Ct));
        Assert.Equal(float.NegativeInfinity, MaxSim.Score(row, empty, Ct));
    }

    [Fact]
    public void GeometryMustMatchEvenForEmptyMatrices()
    {
        Assert.Throws<ArgumentException>(() => MaxSim.Score(new MultiVectorEmbedding(2, []), new MultiVectorEmbedding(3, []), Ct));
        Assert.Throws<ArgumentNullException>(() => MaxSim.Score(null!, new MultiVectorEmbedding(1, [1]), Ct));
        Assert.Throws<ArgumentNullException>(() => MaxSim.Score(new MultiVectorEmbedding(1, [1]), (MultiVectorEmbedding)null!, Ct));
    }

    [Fact]
    public void OverflowIsReportedInsteadOfReturningANonFiniteScore()
    {
        var large = new MultiVectorEmbedding(1, [float.MaxValue]);
        Assert.Throws<ArithmeticException>(() => MaxSim.Score(large, new MultiVectorEmbedding(1, [2]), Ct));
        Assert.Throws<ArithmeticException>(() => MaxSim.Score(new MultiVectorEmbedding(1, [1, 1]), large, Ct));
    }

    [Fact]
    public void BatchScoresKeepInputOrderIncludingEmptyDocuments()
    {
        var query = new MultiVectorEmbedding(2, [1, 0, 0, 1]);
        MultiVectorEmbedding[] documents = [new(2, [-1, -1]), new(2, [1, 1]), new(2, [])];
        Assert.Equal(new float[] { -2, 2, float.NegativeInfinity }, MaxSim.Score(query, documents, Ct));
        Assert.Empty(MaxSim.Score(query, Array.Empty<MultiVectorEmbedding>(), Ct));
        Assert.Throws<ArgumentException>(() => MaxSim.Score(query, new MultiVectorEmbedding[] { null! }, Ct));
        Assert.Throws<ArgumentNullException>(() => MaxSim.Score(query, (IReadOnlyList<MultiVectorEmbedding>)null!, Ct));
    }

    [Fact]
    public void ScoringHonorsCancellationIncludingEmptyInputs()
    {
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        var empty = new MultiVectorEmbedding(2, []);
        Assert.ThrowsAny<OperationCanceledException>(() => MaxSim.Score(empty, empty, cts.Token));
        Assert.ThrowsAny<OperationCanceledException>(() => MaxSim.Score(empty, Array.Empty<MultiVectorEmbedding>(), cts.Token));
    }

    private sealed class MatrixEmbedder : IMultiVectorEmbedder
    {
        public int Dimension => 2;
        public int MaxQueryTokens => 32;
        public int MaxDocumentTokens => 180;
        public int QueryCalls { get; private set; }
        public int DocumentCalls { get; private set; }
        public CancellationToken LastToken { get; private set; }
        public Func<bool, MultiVectorEmbedding[]?>? Results { get; init; }
        public Action? AfterQuery { get; init; }

        public MultiVectorEmbedding[] EmbedQueries(IReadOnlyList<string> queries, Span<int> tokenCounts, CancellationToken cancellationToken = default)
        {
            QueryCalls++;
            LastToken = cancellationToken;
            Assert.Equal("question", Assert.Single(queries));
            Assert.Equal(queries.Count, tokenCounts.Length);
            tokenCounts[0] = 2;
            AfterQuery?.Invoke();
            return Results is { } results ? results(true)! : [new(2, [1, 0, 0, 1])];
        }

        public MultiVectorEmbedding[] EmbedDocuments(IReadOnlyList<string> documents, Span<int> tokenCounts, CancellationToken cancellationToken = default)
        {
            DocumentCalls++;
            LastToken = cancellationToken;
            Assert.Equal(documents.Count, tokenCounts.Length);
            tokenCounts.Fill(1);
            return Results is { } results ? results(false)! : documents.Select(d => new MultiVectorEmbedding(2,
                d switch { "high" => [1, 1], "low" => [-1, -1], _ => [1, 0] })).ToArray();
        }

        public int CountQueryTokens(string query) => 2;
        public int CountDocumentTokens(string document) => 1;
        public TokenLimitCheck ValidateQuery(string query) => new(CountQueryTokens(query), MaxQueryTokens);
        public TokenLimitCheck ValidateDocument(string document) => new(CountDocumentTokens(document), MaxDocumentTokens);
    }

    [Fact]
    public void RerankerEncodesTheQueryOnceAndIntegratesWithRetrievalHelpers()
    {
        using var cts = new CancellationTokenSource();
        var embedder = new MatrixEmbedder();
        IReranker reranker = new MultiVectorReranker(embedder);
        string[] documents = ["tie-a", "high", "tie-b", "low"];
        var ranked = reranker.Rerank("question", documents, static d => d, cancellationToken: cts.Token);
        string[] expected = ["high", "tie-a", "tie-b", "low"];
        Assert.Equal(expected, ranked.Select(r => r.Item));
        Assert.Equal(new float[] { 2, 1, 1, -2 }, ranked.Select(r => r.Score));
        Assert.Equal(1, embedder.QueryCalls);
        Assert.Equal(1, embedder.DocumentCalls);
        Assert.Equal(cts.Token, embedder.LastToken);
    }

    [Fact]
    public void EmptyOrInvalidRequestsDoNoEncoding()
    {
        var embedder = new MatrixEmbedder();
        var reranker = new MultiVectorReranker(embedder);
        Assert.Empty(reranker.Score("question", [], Ct));
        Assert.Throws<ArgumentNullException>(() => new MultiVectorReranker(null!));
        Assert.Throws<ArgumentNullException>(() => reranker.Score(null!, [], Ct));
        Assert.Throws<ArgumentNullException>(() => reranker.Score("question", null!, Ct));
        Assert.Throws<ArgumentException>(() => reranker.Score("question", ["ok", null!], Ct));
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        Assert.ThrowsAny<OperationCanceledException>(() => reranker.Score("question", ["high"], cts.Token));
        Assert.Equal(0, embedder.QueryCalls);
        Assert.Equal(0, embedder.DocumentCalls);
    }

    [Fact]
    public void CancellationAfterQueryDoesNotStartDocumentEncoding()
    {
        using var cts = new CancellationTokenSource();
        var embedder = new MatrixEmbedder { AfterQuery = cts.Cancel };
        Assert.ThrowsAny<OperationCanceledException>(() => new MultiVectorReranker(embedder).Score("question", ["high"], cts.Token));
        Assert.Equal(1, embedder.QueryCalls);
        Assert.Equal(0, embedder.DocumentCalls);
    }

    [Theory]
    [InlineData(true, "null")]
    [InlineData(true, "count")]
    [InlineData(true, "dimension")]
    [InlineData(true, "row")]
    [InlineData(false, "null")]
    [InlineData(false, "count")]
    [InlineData(false, "dimension")]
    [InlineData(false, "row")]
    public void InvalidEncoderResultsFailClearly(bool badQuery, string error)
    {
        var embedder = new MatrixEmbedder
        {
            Results = query => query != badQuery ? [new(2, [1, 0])] : error switch
            {
                "null" => null,
                "count" => [],
                "dimension" => [new(3, [1, 0, 0])],
                _ => [null!],
            },
        };
        Assert.Throws<InvalidOperationException>(() => new MultiVectorReranker(embedder).Score("question", ["high"], Ct));
        Assert.Equal(badQuery ? 0 : 1, embedder.DocumentCalls);
    }
}
