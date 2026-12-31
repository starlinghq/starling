using System.Collections.Concurrent;
using System.Globalization;
using System.Text.Json.Nodes;

/// <summary>Cancellation delays determined before workers start, independent of process hashes and worker assignment.</summary>
internal static class DeadlineSchedule
{
    public const string Version = "seed-cycle-v1";

    public static int[] Create(int seed, int cycle, int requests, int minimumMs, int maximumMs)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(cycle);
        ArgumentOutOfRangeException.ThrowIfNegative(requests);
        ArgumentOutOfRangeException.ThrowIfNegative(minimumMs);
        ArgumentOutOfRangeException.ThrowIfLessThan(maximumMs, minimumMs);
        ArgumentOutOfRangeException.ThrowIfEqual(maximumMs, int.MaxValue);

        // Explicitly seeded Random is repeatable on the recorded .NET runtime. HashCode.Combine is process-randomized.
        var random = new Random(unchecked((seed * 397) ^ cycle));
        var delays = new int[requests];
        for (int request = 0; request < requests; request++)
        {
            delays[request] = random.Next(minimumMs, maximumMs + 1);
        }

        return delays;
    }
}

/// <summary>Bounded copies of wrong outputs; green runs retain no vectors. Snapshots can be attached at every checkpoint.</summary>
internal sealed class SoakMismatchCapture
{
    public const int Limit = 10;
    public const int ValueLimit = 4096;
    public const int DiscreteLimit = 4096;

    private readonly ConcurrentQueue<JsonObject> _samples = new();
    private int _seen;

    public void Add(int cycle, int request, int input, string reason, SoakResult actual, SoakResult reference)
    {
        if (Interlocked.Increment(ref _seen) > Limit)
        {
            return;
        }

        _samples.Enqueue(new JsonObject
        {
            ["cycle"] = cycle,
            ["request"] = request,
            ["input"] = input,
            ["reason"] = reason,
            ["actual"] = Copy(actual),
            ["reference"] = Copy(reference),
            ["largest_value_difference"] = LargestDifference(actual.Values, reference.Values),
        });
    }

    // A JsonNode can have one parent only; give every checkpoint fresh nodes.
    public JsonArray Snapshot() => new(_samples.Select(s => s.DeepClone()).ToArray());

    private static JsonObject Copy(SoakResult result) => new()
    {
        ["discrete"] = result.Discrete[..Math.Min(result.Discrete.Length, DiscreteLimit)],
        ["discrete_length"] = result.Discrete.Length,
        ["values"] = result.Values is null ? null : new JsonArray(result.Values.Take(ValueLimit).Select(Value).ToArray()),
        ["values_length"] = result.Values?.Length,
        ["values_truncated"] = result.Values is { Length: > ValueLimit },
    };

    // Nonfinite output is itself a failure to preserve, not a JSON serialization exception that loses the report.
    private static JsonNode Value(float value) => float.IsFinite(value)
        ? JsonValue.Create(value)!
        : JsonValue.Create(value.ToString("R", CultureInfo.InvariantCulture))!;

    private static JsonObject? LargestDifference(float[]? actual, float[]? reference)
    {
        int index = -1;
        double maximum = -1;
        for (int i = 0; i < Math.Min(actual?.Length ?? 0, reference?.Length ?? 0); i++)
        {
            double difference = Math.Abs(actual![i] - reference![i]);
            if (!double.IsFinite(difference))
            {
                index = i;
                break;
            }

            if (difference > maximum)
            {
                maximum = difference;
                index = i;
            }
        }

        return index < 0 ? null : new JsonObject
        {
            ["index"] = index,
            ["actual"] = Value(actual![index]),
            ["reference"] = Value(reference![index]),
        };
    }
}
