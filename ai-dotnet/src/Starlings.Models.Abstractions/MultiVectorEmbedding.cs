namespace Starlings.Models;

/// <summary>
/// One text's token vectors in a contiguous, row-major matrix. Experimental: the API may change.
/// </summary>
/// <remarks>
/// The encoder decides which tokens to retain and whether to normalize their vectors. The number of retained
/// vectors can differ from the input token count (for example query augmentation or document punctuation removal).
/// Use vectors from the same model and profile together; matching dimensions alone do not make models compatible.
/// </remarks>
public sealed class MultiVectorEmbedding
{
    private readonly float[] _values;

    /// <summary>Copies a matrix with <paramref name="dimension"/> floats per token. Zero tokens are allowed.</summary>
    /// <param name="dimension">Floats per token, at least one.</param>
    /// <param name="values">Finite values in token order, whose length must be a multiple of the dimension.</param>
    /// <exception cref="ArgumentOutOfRangeException">The dimension is below one.</exception>
    /// <exception cref="ArgumentException">The shape is incomplete or a value is not finite.</exception>
    public MultiVectorEmbedding(int dimension, ReadOnlySpan<float> values)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(dimension, 1);
        if (values.Length % dimension != 0)
        {
            throw new ArgumentException("The values must hold a whole number of token vectors.", nameof(values));
        }

        foreach (float value in values)
        {
            if (!float.IsFinite(value))
            {
                throw new ArgumentException("Token vectors must contain only finite values.", nameof(values));
            }
        }

        Dimension = dimension;
        _values = values.ToArray();
    }

    /// <summary>Floats per token vector.</summary>
    public int Dimension { get; }

    /// <summary>The number of retained token vectors.</summary>
    public int TokenCount => _values.Length / Dimension;

    /// <summary>The matrix, in token order. No copy is made by this property.</summary>
    public ReadOnlyMemory<float> Values => _values;

    /// <summary>One token's vector, without allocating or copying.</summary>
    /// <param name="tokenIndex">Zero-based row index.</param>
    /// <exception cref="ArgumentOutOfRangeException">The token index is outside the matrix.</exception>
    public ReadOnlySpan<float> GetVector(int tokenIndex)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(tokenIndex);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(tokenIndex, TokenCount);
        return _values.AsSpan(tokenIndex * Dimension, Dimension);
    }
}
