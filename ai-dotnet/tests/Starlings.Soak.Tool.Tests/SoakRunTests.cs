using System.Text.Json.Nodes;

namespace Starlings.Soak.Tool.Tests;

/// <summary>The soak loop end to end on a fake model: checkpoints, final report, reanalysis.</summary>
public sealed class SoakRunTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("starlings-soak-tests-").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    [Fact]
    public void EnvironmentManifestCanBeCollectedRepeatedlyFromOneLoadSnapshot()
    {
        // Regression: the manifest attached the same load_before node at every checkpoint ("node already has a parent").
        var loadBefore = SoakEnvironment.Load();
        var first = new JsonObject { ["environment"] = SoakEnvironment.Collect(loadBefore, "a") };
        var second = new JsonObject { ["environment"] = SoakEnvironment.Collect(loadBefore, "b") };
        Assert.Equal(first["environment"]!["load_before"]!.ToJsonString(), second["environment"]!["load_before"]!.ToJsonString());
        Assert.NotNull(JsonNode.Parse(second.ToJsonString()));
    }

    [Fact]
    public void ARunWithSeveralCheckpointsFinishesAndCanBeReanalysed()
    {
        // The loop is bounded by wall-clock time only. A fake cycle takes about 0.2 s on an idle machine and up to 2 s on a
        // loaded CI runner (2 cycles in 4 s observed), so the run gets enough time for at least 4 cycles on a loaded runner.
        var options = new SoakOptions
        {
            Duration = TimeSpan.FromSeconds(12),
            Out = _dir,
            CheckpointInterval = TimeSpan.FromMilliseconds(200),
            SampleInterval = TimeSpan.FromMilliseconds(200),
            RequestsPerCycle = 20,
            DeadlineEvery = 5,
            Note = "unit test",
        };

        int exit = new SoakRunner(new FakeWorkload(), options).Run();

        string json = Assert.Single(Directory.GetFiles(_dir, "fake-*.json"));
        var raw = JsonNode.Parse(File.ReadAllText(json))!;
        string verdict = (string)raw["verdict"]!;
        Assert.False(verdict.StartsWith("INCOMPLETE", StringComparison.Ordinal), verdict);
        Assert.Equal(0, exit);
        Assert.True(raw["cycles"]!.AsArray().Count >= 4);
        Assert.Equal(0, (int)raw["wrong_output_count"]!);
        Assert.Equal(0, (int)raw["error_count"]!);
        Assert.True((int)raw["cancellation"]!["deadline_requests_cancelled"]! > 0);
        Assert.Equal(DeadlineSchedule.Version, (string?)raw["options"]!["deadline_schedule"]);
        var trace = raw["cancellation"]!["request_trace"]!.AsArray();
        Assert.Equal(raw["cycles"]!.AsArray().Sum(c => (int)c!["deadline_requests"]!), trace.Count);
        foreach (var request in trace)
        {
            int cycle = (int)request!["cycle"]!;
            int index = (int)request["request"]!;
            Assert.Equal(4, index % 5);
            Assert.Equal(DeadlineSchedule.Create(options.Seed, cycle, 20, 5, 150)[index], (int)request["delay_ms"]!);
            Assert.Equal("cancelled", (string?)request["outcome"]);
        }

        Assert.Contains("Short development run", File.ReadAllText(Path.ChangeExtension(json, ".md")), StringComparison.Ordinal);

        Assert.Equal(0, Reanalysis.Run([json]));
        Assert.Equal(0, Reanalysis.Run([json]));
    }

    [Fact]
    public void KeepLoadedLoadsOnceServesEveryCycleAndDisposesAtTheEnd()
    {
        // Bounded by wall-clock time only, like the run above: a fake cycle (two settled memory samples) can take up to 2 s
        // on a loaded CI runner, so the run gets enough time for at least 2 cycles there (#143).
        var options = SoakOptions.Parse(["--out", _dir, "--duration", "8s", "--keep-loaded", "--requests-per-cycle", "10", "--deadline-every", "0", "--sample-interval", "200ms"]);
        Assert.True(options.KeepLoaded);
        var workload = new FakeWorkload();

        int exit = new SoakRunner(workload, options).Run();

        Assert.Equal(0, exit);
        Assert.Equal(1, workload.Loads);
        Assert.Equal(1, workload.Disposals);
        string json = Assert.Single(Directory.GetFiles(_dir, "fake-*.json"));
        var raw = JsonNode.Parse(File.ReadAllText(json))!;
        Assert.True((bool)raw["options"]!["keep_loaded"]!);
        Assert.True(raw["cycles"]!.AsArray().Count >= 2);
        Assert.Contains("Keep loaded (diagnostic)", File.ReadAllText(Path.ChangeExtension(json, ".md")), StringComparison.Ordinal);
    }

    [Fact]
    public void WrongOutputVectorsSurviveCheckpointsAndReanalysis()
    {
        var options = new SoakOptions
        {
            Duration = TimeSpan.FromSeconds(4),
            Out = _dir,
            CheckpointInterval = TimeSpan.FromMilliseconds(20),
            SampleInterval = TimeSpan.FromMilliseconds(200),
            RequestsPerCycle = 20,
            DeadlineEvery = 0,
        };

        Assert.Equal(1, new SoakRunner(new FakeWorkload(mismatches: true), options).Run());
        string json = Assert.Single(Directory.GetFiles(_dir, "fake-*.json"));
        var raw = JsonNode.Parse(File.ReadAllText(json))!;
        Assert.True((int)raw["wrong_output_count"]! >= SoakMismatchCapture.Limit);
        Assert.Equal(0, (int)raw["error_count"]!);
        var details = raw["wrong_output_details"]!.AsArray();
        Assert.Equal(SoakMismatchCapture.Limit, details.Count);
        foreach (var detail in details)
        {
            float actual = detail!["actual"]!["values"]![0]!.GetValue<float>();
            float reference = detail["reference"]!["values"]![0]!.GetValue<float>();
            Assert.Equal(reference + 1, actual);
        }

        string captured = details.ToJsonString();
        Assert.Equal(1, Reanalysis.Run([json]));
        Assert.Equal(captured, JsonNode.Parse(File.ReadAllText(json))!["wrong_output_details"]!.ToJsonString());
    }

    [Fact]
    public void DeadlineTraceIsBoundedWhileEveryCompletedRequestIsCounted()
    {
        var options = new SoakOptions
        {
            Duration = TimeSpan.FromSeconds(4),
            Out = _dir,
            RequestsPerCycle = 1200,
            DeadlineEvery = 2,
            SampleInterval = TimeSpan.FromMilliseconds(200),
        };

        Assert.Equal(0, new SoakRunner(new FakeWorkload(fastDeadlines: true), options).Run());
        string json = Assert.Single(Directory.GetFiles(_dir, "fake-*.json"));
        var raw = JsonNode.Parse(File.ReadAllText(json))!;
        var cancellation = raw["cancellation"]!;
        int limit = (int)cancellation["request_trace_limit"]!;
        Assert.Equal(limit, cancellation["request_trace"]!.AsArray().Count);
        Assert.True((bool)cancellation["request_trace_truncated"]!);
        Assert.Equal(raw["cycles"]!.AsArray().Sum(c => (int)c!["deadline_requests"]!), (int)cancellation["deadline_requests_completed_before_deadline"]!);
        Assert.All(cancellation["request_trace"]!.AsArray(), r => Assert.Equal("completed", (string?)r!["outcome"]));
    }

    private sealed class FakeWorkload(bool mismatches = false, bool fastDeadlines = false) : SoakWorkload
    {
        public int Loads;
        public int Disposals;
        public bool Mismatches { get; } = mismatches;
        public bool FastDeadlines { get; } = fastDeadlines;

        public override string Name => "fake";

        public override int DefaultRequestsPerCycle => 20;

        public override string Profile(SoakOptions options) => "fake/cpu";

        public override string? Locate(SoakOptions options) => null;

        public override JsonObject Artifacts() => new() { ["repository"] = "fake/fake", ["revision"] = new string('0', 40) };

        public override ISoakInstance Load(SoakOptions options)
        {
            Interlocked.Increment(ref Loads);
            return new Instance(this);
        }

        private sealed class Instance(FakeWorkload owner) : ISoakInstance
        {
            private int _disposed;
            private int _runs;

            public IReadOnlyList<string> SessionProviders => ["fake"];

            public SoakResult Run(int input, CancellationToken cancellationToken)
            {
                ObjectDisposedException.ThrowIf(_disposed != 0, this);
                bool wrong = owner.Mismatches && Interlocked.Increment(ref _runs) > SoakWorkload.InputCount;
                return new SoakResult($"input {input}", [input + (wrong ? 1 : 0), input * 0.5f]);
            }

            public void RunLong(CancellationToken cancellationToken)
            {
                if (owner.FastDeadlines)
                {
                    return;
                }

                // Far longer than the longest deadline (150 ms), so a starved timer thread on a loaded runner still cancels
                // the request instead of letting it complete before the deadline (#143).
                cancellationToken.WaitHandle.WaitOne(TimeSpan.FromSeconds(30));
                cancellationToken.ThrowIfCancellationRequested();
            }

            public void Dispose()
            {
                _disposed = 1;
                Interlocked.Increment(ref owner.Disposals);
            }
        }
    }
}
