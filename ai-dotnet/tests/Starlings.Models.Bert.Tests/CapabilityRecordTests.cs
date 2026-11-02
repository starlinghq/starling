using Starlings.TestSupport;

namespace Starlings.Models.Bert.Tests;

/// <summary>
/// The generated capability records (<see cref="BertCapabilities.ProfileCapabilities"/>) cover every registry profile of
/// the model families this package serves and equal each manifest field for field. Weight-free; runs in CI.
/// </summary>
public sealed class CapabilityRecordTests
{
    // The model families named in the header of the package's ProfileCapabilities.g.cs, one per built-in profile.
    private static readonly string[] Families =
    [
        "all-minilm-l6-v2", "bge-small-en-v1.5", "bge-base-en-v1.5", "bge-m3", "ms-marco-minilm-l6-v2", "bge-reranker-v2-m3",
        "nomic-embed-text-v1.5",
    ];

    [Fact]
    public void CapabilityRecordsEqualTheManifests()
    {
        string root = BuiltInProfileTests.RepositoryRoot();
        CapabilityRecordChecks.AssertRecordsEqualManifests(
            BertCapabilities.ProfileCapabilities,
            Families.SelectMany(family => RegistryManifest.Family(root, family)));
    }

    [Fact]
    public void EveryBuiltInProfileHasAFamily()
    {
        // BuiltInIds are candidate names (minilm, bge-small, ...); each candidate profile's id names its registry family.
        var builtInFamilies = BertModelProfile.BuiltInIds
            .Select(name => BertModelProfile.BuiltIn(name).Id.Split('/')[0])
            .Order(StringComparer.Ordinal);
        Assert.Equal(builtInFamilies, Families.Order(StringComparer.Ordinal));
    }

    [Fact]
    public void FamiliesMatchTheGeneratedSourceHeader()
    {
        string source = Path.Combine(
            BuiltInProfileTests.RepositoryRoot(), "ai-dotnet", "src", "Starlings.Models.Bert", "ProfileCapabilities.g.cs");
        const string Prefix = "// catalog:capabilities profiles=";
        string header = File.ReadLines(source).Single(line => line.StartsWith(Prefix, StringComparison.Ordinal));
        string[] globs = header[Prefix.Length..].Split(',');
        Assert.Equal(Families.Select(family => family + "/*"), globs);
    }
}
