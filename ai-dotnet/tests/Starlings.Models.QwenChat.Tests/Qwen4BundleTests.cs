using Starlings.Acquisition;

namespace Starlings.Models.QwenChat.Tests;

public sealed class Qwen4BundleTests
{
    [Theory]
    [InlineData("frost3", "Tundra", 5, 31092867576L)]
    [InlineData("frost3.5", "Tundra", 5, 32267272728L)]
    [InlineData("frost4", "Tundra", 5, 34616082936L)]
    [InlineData("ht4-abliterated", "Halogen", 12, 40303595468L)]
    [InlineData("ud-q6-k-xl", "GGUF", 2, 52211487008L)]
    [InlineData("q8-0", "GGUF", 2, 59993231392L)]
    [InlineData("bf16", "GGUF", 3, 112810988000L)]
    public void EmbeddedLockMatchesPackageAndDistribution(string variant, string runtime, int count, long bytes)
    {
        string id = "qwen4-35b-a3b-" + variant;
        var bundle = Qwen4Bundle.FromId(id);
        var path = Path.Combine(TemplateCorpus.RepositoryRoot, "ai-dotnet", "src", "Starlings.Models.QwenChat",
            "locks", id + ".checkpoint.lock.json");
        var packaged = ModelAssetLock.Load(path);
        Assert.Equal(packaged.ToJson(), bundle.Lock.ToJson());
        Assert.Equal(id, bundle.Lock.Name);
        Assert.Equal(runtime, bundle.Runtime);
        Assert.Equal(count, bundle.Lock.Files.Count);
        Assert.Equal(bytes, bundle.Lock.TotalSize);
        Assert.Contains(bundle.EntryPoint, bundle.Lock.Files);
        Assert.All(bundle.Lock.Files, f => Assert.Null(f.Source));
        if (runtime == "Tundra")
        {
            Assert.Equal(id, Assert.Single(bundle.Routes));
            Assert.True(bundle.EntryPoint.Size < 24L << 30);
            Assert.Equal(11520258240L, bundle.Lock.GetFile("ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf").Size);
        }
        else if (runtime == "GGUF")
        {
            Assert.True(bundle.EntryPoint.Size > 24L << 30);
            Assert.Empty(bundle.Routes);
        }
    }

    [Fact]
    public void RoutingPresetsShareOneHalogenCheckpoint()
    {
        var ht4 = Assert.Single(Qwen4Bundle.All, b => b.Runtime == "Halogen");
        Assert.Equal(["qwen4-abliterated", "qwen4-fast", "qwen4-reason", "qwen4-deep"], ht4.Routes);
        Assert.Equal("b1316f17e622439b1f1e004296c69e53b026055f1816e80210478f66ac39f49e", ht4.EntryPoint.Sha256);
        Assert.Throws<ArgumentException>(() => Qwen4Bundle.FromId("qwen4-fast"));
    }
}
