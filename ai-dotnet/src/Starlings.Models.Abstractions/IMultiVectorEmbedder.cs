namespace Starlings.Models;

/// <summary>
/// Asymmetric token-vector encoding for late-interaction retrieval. Experimental: the API may change.
/// </summary>
/// <remarks>
/// Query and document processing are distinct: a model may add different markers, augment a query with mask-token
/// vectors, or remove punctuation vectors from a document. Each implementation states its processing, truncation
/// and normalization policy. This interface does not map token matrices to a single-vector embedding generator.
/// </remarks>
public interface IMultiVectorEmbedder
{
    /// <summary>Floats per retained token vector, for both queries and documents.</summary>
    int Dimension { get; }

    /// <summary>Query input tokens at most, including special tokens and markers.</summary>
    int MaxQueryTokens { get; }

    /// <summary>Document input tokens at most, including special tokens and markers.</summary>
    int MaxDocumentTokens { get; }

    /// <summary>Encodes queries in input order, applying the profile's query processing.</summary>
    /// <param name="queries">Queries; none may be null.</param>
    /// <param name="tokenCounts">Exactly one count per query, after truncation and before any mask-token augmentation.</param>
    /// <param name="cancellationToken">Cancels the call; no partial results are returned.</param>
    /// <returns>One matrix per query, with <see cref="Dimension"/> floats per retained token.</returns>
    MultiVectorEmbedding[] EmbedQueries(IReadOnlyList<string> queries, Span<int> tokenCounts, CancellationToken cancellationToken = default);

    /// <summary>Encodes documents in input order, applying the profile's document processing.</summary>
    /// <param name="documents">Documents; none may be null.</param>
    /// <param name="tokenCounts">Exactly one count per document, after truncation and before removing any output vectors.</param>
    /// <param name="cancellationToken">Cancels the call; no partial results are returned.</param>
    /// <returns>One matrix per document, with <see cref="Dimension"/> floats per retained token.</returns>
    MultiVectorEmbedding[] EmbedDocuments(IReadOnlyList<string> documents, Span<int> tokenCounts, CancellationToken cancellationToken = default);

    /// <summary>Query tokens before truncation, including special tokens and markers, excluding augmentation.</summary>
    int CountQueryTokens(string query);

    /// <summary>Document tokens before truncation, including special tokens and markers.</summary>
    int CountDocumentTokens(string document);

    /// <summary>Checks the query's token limit without embedding it or throwing for an input above the limit.</summary>
    TokenLimitCheck ValidateQuery(string query);

    /// <summary>Checks the document's token limit without embedding it or throwing for an input above the limit.</summary>
    TokenLimitCheck ValidateDocument(string document);
}
