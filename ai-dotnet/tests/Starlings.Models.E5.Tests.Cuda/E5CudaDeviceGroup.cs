namespace Starlings.Models.E5.Tests.Cuda;

/// <summary>
/// Device-wide drain measurements must run without other test classes queuing CUDA work in this process.
/// Concurrency within an individual regression test remains intentional.
/// </summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class E5CudaDeviceGroup
{
    public const string Name = "E5 CUDA device-wide measurements";
}
