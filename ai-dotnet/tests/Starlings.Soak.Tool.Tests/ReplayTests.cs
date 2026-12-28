using System.Text.Json.Nodes;

namespace Starlings.Soak.Tool.Tests;

public sealed class ReplayTests
{
    [Fact]
    public void SeedCycleV1HasAFixedScheduleAcrossProcesses()
    {
        // A fixed vector catches accidentally reintroducing a process-salted hash (same-process repetition cannot).
        int[] expected = [11, 35, 55, 77, 137, 77, 40, 114, 138, 88, 82, 38];
        Assert.Equal(expected, DeadlineSchedule.Create(73, 4, expected.Length, 5, 150));
    }

    [Fact]
    public void DelaysAreRepeatableByCycleAndRequestRegardlessOfReadOrder()
    {
        var first = DeadlineSchedule.Create(73, 4, 20, 5, 150);
        var otherCycle = DeadlineSchedule.Create(73, 5, 20, 5, 150);
        var repeated = DeadlineSchedule.Create(73, 4, 20, 5, 150);
        int[] reversedRequests = Enumerable.Range(0, first.Length).Reverse().ToArray();
        foreach (int request in reversedRequests)
        {
            Assert.Equal(first[request], repeated[request]);
        }

        Assert.False(first.SequenceEqual(otherCycle));
        Assert.False(first.SequenceEqual(DeadlineSchedule.Create(74, 4, 20, 5, 150)));
        Assert.Equal(first[..5], DeadlineSchedule.Create(73, 4, 5, 5, 150));
    }

    [Fact]
    public void DelaysIncludeBothBoundsAndAcceptExtremeSeeds()
    {
        var delays = DeadlineSchedule.Create(int.MinValue, int.MaxValue, 10_000, 5, 150);
        Assert.All(delays, delay => Assert.InRange(delay, 5, 150));
        Assert.Contains(5, delays);
        Assert.Contains(150, delays);
    }

    [Fact]
    public void CapturedValuesAreCopiesAndNonfiniteValuesRemainSerializable()
    {
        var capture = new SoakMismatchCapture();
        float[] values = [0.25f, float.NaN, float.PositiveInfinity, float.NegativeInfinity];
        var actual = new SoakResult("actual", values);
        var reference = new SoakResult("reference", [0, 0, 0, 0]);
        capture.Add(4, 2, 1, "mismatch", actual, reference);
        values[0] = 100;

        // Attaching one snapshot must not steal nodes from later checkpoints.
        var first = new JsonObject { ["details"] = capture.Snapshot() };
        var second = new JsonObject { ["details"] = capture.Snapshot() };
        Assert.Equal(first.ToJsonString(), second.ToJsonString());
        var saved = first["details"]![0]!["actual"]!["values"]!;
        Assert.Equal(0.25f, saved[0]!.GetValue<float>());
        Assert.Equal("NaN", saved[1]!.GetValue<string>());
        Assert.Equal("Infinity", saved[2]!.GetValue<string>());
        Assert.Equal("-Infinity", saved[3]!.GetValue<string>());
        Assert.NotNull(JsonNode.Parse(first.ToJsonString()));
    }

    [Fact]
    public void CaptureIsBoundedUnderConcurrencyAndKeepsTheWorstValueBeyondThePrefix()
    {
        var capture = new SoakMismatchCapture();
        var values = new float[SoakMismatchCapture.ValueLimit + 1];
        values[^1] = 1;
        var actual = new SoakResult(new string('x', SoakMismatchCapture.DiscreteLimit + 1), values);
        var reference = new SoakResult("reference", new float[values.Length]);
        Parallel.For(0, 100, i => capture.Add(0, i, 0, "mismatch", actual, reference));

        var samples = capture.Snapshot();
        Assert.Equal(SoakMismatchCapture.Limit, samples.Count);
        foreach (var sample in samples)
        {
            var stored = sample!["actual"]!;
            Assert.Equal(SoakMismatchCapture.ValueLimit, stored["values"]!.AsArray().Count);
            Assert.Equal(values.Length, stored["values_length"]!.GetValue<int>());
            Assert.True(stored["values_truncated"]!.GetValue<bool>());
            Assert.Equal(SoakMismatchCapture.DiscreteLimit, stored["discrete"]!.GetValue<string>().Length);
            var worst = sample["largest_value_difference"]!;
            Assert.Equal(values.Length - 1, worst["index"]!.GetValue<int>());
            Assert.Equal(1f, worst["actual"]!.GetValue<float>());
            Assert.Equal(0f, worst["reference"]!.GetValue<float>());
        }
    }
}
