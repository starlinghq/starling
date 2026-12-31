using Starlings.Runtime.Onnx;
using Starlings.TestSupport;

namespace Starlings.Models.Lfm3.Tests;

/// <summary>Weight-free regression checks of request state across prefill, decode and additional input.</summary>
public sealed class Lfm3SequenceTests
{
    [Fact]
    public void AppendAfterStepConsumesThePendingTokenExactlyOnce()
    {
        WithModel(model =>
        {
            using var sequence = model.CreateSequence();
            sequence.AppendTokens([10, 20]);
            Assert.Equal(0, sequence.Step());
            Assert.Equal(3, sequence.Length);

            sequence.AppendTokens([30]);
            Assert.Equal(4, sequence.Length);
            Assert.False(sequence.IsDone);

            Assert.Equal(0, sequence.Step());
            Assert.Equal(5, sequence.Length);
            Assert.False(sequence.IsDone);
            Assert.Equal(0, sequence.Step());
            Assert.Equal(6, sequence.Length);
            Assert.True(sequence.IsDone);
        });
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void CancelledRunPreservesThePendingToken(bool append)
    {
        WithModel(model =>
        {
            using var sequence = model.CreateSequence();
            sequence.AppendTokens([10, 20]);
            sequence.Step();
            using var cancellation = new CancellationTokenSource();
            cancellation.Cancel();

            Assert.ThrowsAny<OperationCanceledException>(() =>
            {
                if (append)
                {
                    sequence.AppendTokens([30], cancellation.Token);
                }
                else
                {
                    sequence.Step(cancellation.Token);
                }
            });
            Assert.Equal(3, sequence.Length);
            sequence.AppendTokens([30]);
            Assert.Equal(4, sequence.Length);
        });
    }

    private static void WithModel(Action<Lfm3Model> check)
    {
        string path = Path.Combine(Path.GetTempPath(), $"lfm3-sequence-{Guid.NewGuid():N}.onnx");
        try
        {
            File.WriteAllBytes(path, TestModels.FakeLfm3);
            using var model = Lfm3Model.Create(path, Lfm3Precision.Fp32, new Lfm3Options
            {
                ContextLength = 6,
                Session = new OnnxSessionOptions { IntraOpNumThreads = 1, ComputeModelSha256 = false },
            });
            check(model);
        }
        finally
        {
            File.Delete(path);
        }
    }
}
