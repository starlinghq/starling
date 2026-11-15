using Starlings.Models.Kev;
using Starlings.Runtime.Onnx;

namespace Starlings.Models.Kev.Tests;

/// <summary>
/// The <see cref="KevOptions.BindStateCacheToDevice"/> option without a GPU: it defaults off, and validation refuses it
/// off CUDA (directly and through <see cref="KevDecisionModel.CanLoad"/>). The device path itself is exercised on the
/// 4060 Ti (Starlings.Models.Kev.Tests.Cuda, DeviceBindingTests; evidence docs/evidence/kev-cuda-2026-11-15/).
/// </summary>
public sealed class DeviceBindingOptionTests
{
    private static KevOptions CpuOptions => new() { Session = new OnnxSessionOptions { Provider = OnnxExecutionProvider.Cpu } };

    [Fact]
    public void OptionDefaultsToOff()
    {
        Assert.False(new KevOptions().BindStateCacheToDevice);
        new KevOptions { BindStateCacheToDevice = false }.Validate();
        new KevOptions { BindStateCacheToDevice = false, Session = new OnnxSessionOptions { Provider = OnnxExecutionProvider.Cpu } }.Validate();
    }

    [Fact]
    public void OptionRequiresTheCudaProvider()
    {
        var ex = Assert.Throws<NotSupportedException>(() => new KevOptions { BindStateCacheToDevice = true }.Validate());
        Assert.Contains(nameof(KevOptions.BindStateCacheToDevice), ex.Message, StringComparison.Ordinal);

        ex = Assert.Throws<NotSupportedException>(
            () => new KevOptions { BindStateCacheToDevice = true, Session = CpuOptions.Session }.Validate());
        Assert.Contains(nameof(KevOptions.BindStateCacheToDevice), ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void CanLoadRejectsTheOptionOnCpuWithAReason()
    {
        Assert.False(KevDecisionModel.CanLoad(new KevOptions { BindStateCacheToDevice = true, Session = CpuOptions.Session }, out string? reason));
        Assert.Contains(nameof(KevOptions.BindStateCacheToDevice), reason, StringComparison.Ordinal);
    }

    [Fact]
    public void OptionsRoundTripInWithExpressions()
    {
        KevOptions options = new KevOptions { BindStateCacheToDevice = true } with { Temperature = 1.0 };
        Assert.True(options.BindStateCacheToDevice);
        Assert.Equal(1.0, options.Temperature);
    }
}
