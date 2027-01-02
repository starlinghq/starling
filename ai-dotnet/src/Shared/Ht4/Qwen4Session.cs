#if STARLINGS_CUDA
namespace Starlings.Runtime.Cuda;
#else
namespace Starlings.Runtime.Rocm;
#endif

/// <summary>Single-device, single-sequence Qwen4 HT4 text inference. One instance owns its weights and scratch space.</summary>
/// <remarks>Create, call and dispose on one dedicated thread. Supply token IDs from the matching tokenizer.
/// Each request starts a new context. Generation ends on an end token or the requested budget.</remarks>
public sealed class Qwen4Session : IDisposable
{
    private readonly int _owner = Environment.CurrentManagedThreadId;
    private readonly Qwen4 _model;
    private readonly bool _speculate;
    private bool _disposed;

    /// <summary>Maximum total prompt and response length in tokens.</summary>
    public const int ContextLength = Qwen4.Capacity;

    /// <summary>Loads the pinned text model, n-gram table and optionally the v2 drafter from an immutable local directory.
    /// Checks SHA-256 before initializing the GPU. The caller must keep these files unchanged until disposal.</summary>
    public Qwen4Session(string directory, bool useDrafter = true)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        string root = Path.GetFullPath(directory);
        string model = Verified(Qwen4Assets.Model, Qwen4Assets.ModelHash);
        string table = Verified(Qwen4Assets.Table, Qwen4Assets.TableHash);
        string? draft = useDrafter ? Verified(Qwen4Assets.Draft, Qwen4Assets.DraftHash) : null;
        _speculate = useDrafter;
        _model = new Qwen4(model, table, draft);

        string Verified(string name, string hash)
        {
            string path = Path.Combine(root, name);
            return Qwen4Assets.Matches(path, hash) ? path : throw new InvalidDataException($"Unexpected SHA-256 for {name}.");
        }
    }

    /// <summary>Greedily generates up to <paramref name="maxTokens"/> new IDs, excluding the prompt and stop tokens.
    /// Checks cancellation at prefill and verification boundaries. A cancelled request can be followed by a fresh call.</summary>
    public int[] Generate(ReadOnlySpan<int> prompt, int maxTokens, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        CheckThread();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxTokens);
        if (prompt.IsEmpty || prompt.Length > ContextLength - maxTokens)
        {
            throw new ArgumentException("Expected a non-empty prompt and a total budget within the context length.", nameof(prompt));
        }

        foreach (int id in prompt)
        {
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((uint)id, (uint)Qwen4.Vocab, nameof(prompt));
        }

        cancellationToken.ThrowIfCancellationRequested();
        _model.Reset(speculate: _speculate);
        while (prompt.Length > Qwen4.Chunk)
        {
            _model.Forward(prompt[..Qwen4.Chunk], []);
            prompt = prompt[Qwen4.Chunk..];
            cancellationToken.ThrowIfCancellationRequested();
        }

        int[] tokens = new int[maxTokens];
        tokens[0] = _model.Greedy(prompt);
        int count = 1;
        while (count < maxTokens && !Stop(tokens[count - 1]))
        {
            cancellationToken.ThrowIfCancellationRequested();
            int last = tokens[count - 1];
            if (!_speculate)
            {
                tokens[count++] = _model.Greedy([last]);
                continue;
            }

            int width = Math.Min(maxTokens - count, Qwen4.VerifyRows);
            count += _model.GreedyStep(last, tokens.AsSpan(count, width), out _);
            if (maxTokens - count >= 2 && !Stop(tokens[count - 1]))
            {
                _model.QueueDraft(tokens[count - 1]);
            }
        }

        if (Stop(tokens[count - 1]))
        {
            --count;
        }

        return count == tokens.Length ? tokens : tokens[..count];

        static bool Stop(int token) => token is 248046 or 248044;
    }

    private void CheckThread()
    {
        if (Environment.CurrentManagedThreadId != _owner)
        {
            throw new InvalidOperationException("Use the GPU session on the thread that created it.");
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (!_disposed)
        {
            CheckThread();
            _disposed = true;
            _model.Dispose();
        }
    }
}
