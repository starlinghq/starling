namespace Starlings.Models;

/// <summary>
/// Exact late-interaction scoring: sum, over query vectors, of the largest dot product with any document vector.
/// Experimental: the API may change.
/// </summary>
/// <remarks>
/// Scalar float32 multiplication and addition run in increasing dimension order, then query-token order. No
/// normalization, masking, token removal or approximate search is performed. An empty query scores zero; a nonempty
/// query against an empty document scores negative infinity. Scores compare documents only for one query and profile.
/// </remarks>
public static class MaxSim
{
    /// <summary>Scores one query against one document without allocating.</summary>
    /// <param name="query">The query matrix.</param>
    /// <param name="document">The document matrix of the same dimension and model profile.</param>
    /// <param name="cancellationToken">Checked before scoring and before each query vector.</param>
    /// <exception cref="ArgumentException">The matrix dimensions differ.</exception>
    /// <exception cref="ArithmeticException">A dot product or the total overflows float32.</exception>
    public static float Score(MultiVectorEmbedding query, MultiVectorEmbedding document, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(query);
        ArgumentNullException.ThrowIfNull(document);
        cancellationToken.ThrowIfCancellationRequested();
        if (query.Dimension != document.Dimension)
        {
            throw new ArgumentException("Query and document dimensions must match.", nameof(document));
        }

        if (query.TokenCount == 0)
        {
            return 0;
        }

        if (document.TokenCount == 0)
        {
            return float.NegativeInfinity;
        }

        float score = 0;
        for (int q = 0; q < query.TokenCount; q++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ReadOnlySpan<float> queryVector = query.GetVector(q);
            float maximum = float.NegativeInfinity;
            for (int d = 0; d < document.TokenCount; d++)
            {
                ReadOnlySpan<float> documentVector = document.GetVector(d);
                float dot = 0;
                for (int i = 0; i < queryVector.Length; i++)
                {
                    dot += queryVector[i] * documentVector[i];
                }

                if (!float.IsFinite(dot))
                {
                    throw new ArithmeticException("A token-vector dot product overflowed float32.");
                }

                maximum = Math.Max(maximum, dot);
            }

            score += maximum;
            if (!float.IsFinite(score))
            {
                throw new ArithmeticException("The MaxSim total overflowed float32.");
            }
        }

        return score;
    }

    /// <summary>Scores documents in input order. Allocates only the result array.</summary>
    /// <param name="query">The query matrix.</param>
    /// <param name="documents">Document matrices; none may be null.</param>
    /// <param name="cancellationToken">Cancels the call; no partial results are returned.</param>
    public static float[] Score(MultiVectorEmbedding query, IReadOnlyList<MultiVectorEmbedding> documents, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(query);
        ArgumentNullException.ThrowIfNull(documents);
        cancellationToken.ThrowIfCancellationRequested();
        var result = new float[documents.Count];
        for (int i = 0; i < documents.Count; i++)
        {
            result[i] = Score(query, documents[i] ?? throw new ArgumentException($"Document {i} is null.", nameof(documents)), cancellationToken);
        }

        return result;
    }
}
