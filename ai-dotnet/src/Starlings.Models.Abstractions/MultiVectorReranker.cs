namespace Starlings.Models;

/// <summary>
/// An <see cref="IReranker"/> over an <see cref="IMultiVectorEmbedder"/> and exact <see cref="MaxSim"/> scoring.
/// Experimental: the API may change. The caller retains ownership of the embedder.
/// </summary>
/// <param name="embedder">The query and document encoder; concurrent calls require it to support concurrency.</param>
public sealed class MultiVectorReranker(IMultiVectorEmbedder embedder) : IReranker
{
    private readonly IMultiVectorEmbedder _embedder = embedder ?? throw new ArgumentNullException(nameof(embedder));

    /// <summary>Encodes the query once, encodes documents in one batch, and returns MaxSim scores in document order.</summary>
    /// <param name="query">The query.</param>
    /// <param name="documents">Documents; none may be null. An empty list returns no scores and does not encode the query.</param>
    /// <param name="cancellationToken">Passed to both encoder calls and the scorer.</param>
    /// <returns>One raw MaxSim score per document.</returns>
    /// <exception cref="InvalidOperationException">The embedder returned an invalid result count, null matrix or dimension.</exception>
    public float[] Score(string query, IReadOnlyList<string> documents, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(query);
        ArgumentNullException.ThrowIfNull(documents);
        cancellationToken.ThrowIfCancellationRequested();
        for (int i = 0; i < documents.Count; i++)
        {
            if (documents[i] is null)
            {
                throw new ArgumentException($"Document {i} is null.", nameof(documents));
            }
        }

        if (documents.Count == 0)
        {
            return [];
        }

        MultiVectorEmbedding[] queries = _embedder.EmbedQueries([query], stackalloc int[1], cancellationToken);
        CheckResults(queries, 1);
        cancellationToken.ThrowIfCancellationRequested();
        MultiVectorEmbedding[] encoded = _embedder.EmbedDocuments(documents, new int[documents.Count], cancellationToken);
        CheckResults(encoded, documents.Count);
        return MaxSim.Score(queries[0], encoded, cancellationToken);
    }

    private void CheckResults(MultiVectorEmbedding[]? embeddings, int count)
    {
        if (embeddings is null || embeddings.Length != count || embeddings.Any(e => e is null || e.Dimension != _embedder.Dimension))
        {
            throw new InvalidOperationException("The embedder must return one matrix per input with its declared dimension.");
        }
    }
}
