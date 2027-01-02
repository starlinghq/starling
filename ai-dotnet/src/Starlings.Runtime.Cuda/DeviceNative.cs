using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Starlings.Runtime.Cuda;

// CUDA Driver API and NVRTC. Use only a retained primary context on the calling thread.
internal static unsafe partial class DeviceNative
{
    private const string Runtime = "libcuda.so.1";
    private const string Compiler = "libnvrtc.so.13";

    // cuMemcpyHtoD from pageable memory may return after staging. The following
    // pair_weights launch must observe the default stream transfer before reading.
    internal const uint StreamFlags = 0;

    [LibraryImport(Runtime, EntryPoint = "cuInit")]
    private static partial int Init(uint flags);

    [LibraryImport(Runtime, EntryPoint = "cuDeviceGetCount")]
    private static partial int Count(out int count);

    [LibraryImport(Runtime, EntryPoint = "cuDeviceComputeCapability")]
    private static partial int Capability(out int major, out int minor, int device);

    [LibraryImport(Runtime, EntryPoint = "cuDevicePrimaryCtxRetain")]
    private static partial int Retain(out nint context, int device);

    [LibraryImport(Runtime, EntryPoint = "cuDevicePrimaryCtxRelease_v2")]
    private static partial int Release(int device);

    [LibraryImport(Runtime, EntryPoint = "cuCtxPushCurrent_v2")]
    private static partial int Push(nint context);

    [LibraryImport(Runtime, EntryPoint = "cuCtxPopCurrent_v2")]
    private static partial int Pop(out nint context);

    internal static int GetDeviceCount(out int count)
    {
        Check(Init(0));
        return Count(out count);
    }

    internal static string Architecture()
    {
        Check(Init(0));
        Check(Capability(out int major, out int minor, 0));
        if (major < 8)
        {
            throw new PlatformNotSupportedException("CUDA HT4 requires SM 80 or newer.");
        }

        return FormattableString.Invariant($"--gpu-architecture=sm_{major}{minor}");
    }

    internal static bool IsSm89()
    {
        Check(Capability(out int major, out int minor, 0));
        return major == 8 && minor == 9;
    }

    internal static void AcquireDevice()
    {
        Check(Retain(out nint context, 0));
        int status = Push(context);
        if (status != 0)
        {
            Check(Release(0));
            Check(status);
        }
    }

    internal static void ReleaseDevice()
    {
        Check(Pop(out _));
        Check(Release(0));
    }

    [LibraryImport(Runtime, EntryPoint = "cuDeviceGetName")]
    internal static partial int GetDeviceName(byte* name, int capacity, int device);

    [LibraryImport(Runtime, EntryPoint = "cuStreamCreate")]
    internal static partial int StreamCreate(out nint stream, uint flags);

    [LibraryImport(Runtime, EntryPoint = "cuStreamSynchronize")]
    internal static partial int Synchronize(nint stream);

    [LibraryImport(Runtime, EntryPoint = "cuStreamDestroy_v2")]
    internal static partial int StreamDestroy(nint stream);

    [LibraryImport(Runtime, EntryPoint = "cuModuleLoadData")]
    internal static partial int Load(out nint module, byte* image);

    [LibraryImport(Runtime, EntryPoint = "cuModuleUnload")]
    internal static partial int Unload(nint module);

    [LibraryImport(Runtime, EntryPoint = "cuModuleGetFunction", StringMarshalling = StringMarshalling.Utf8)]
    internal static partial int Function(out nint function, nint module, string name);

    [LibraryImport(Runtime, EntryPoint = "cuLaunchKernel")]
    internal static partial int Launch(nint function, uint gx, uint gy, uint gz, uint bx, uint by, uint bz,
        uint sharedBytes, nint stream, void** parameters, void** extra);

    [LibraryImport(Runtime, EntryPoint = "cuMemAlloc_v2")]
    internal static partial int Alloc(out nint address, nuint bytes);

    [LibraryImport(Runtime, EntryPoint = "cuMemFree_v2")]
    internal static partial int Free(nint address);

    [LibraryImport(Runtime, EntryPoint = "cuMemcpyHtoD_v2")]
    private static partial int Upload(nint destination, nint source, nuint bytes);

    [LibraryImport(Runtime, EntryPoint = "cuMemcpyDtoH_v2")]
    private static partial int Download(nint destination, nint source, nuint bytes);

    internal static int Copy(nint destination, nint source, nuint bytes, int direction) =>
        direction == 1 ? Upload(destination, source, bytes) : Download(destination, source, bytes);

    [LibraryImport(Compiler, EntryPoint = "nvrtcCreateProgram", StringMarshalling = StringMarshalling.Utf8)]
    internal static partial int CreateProgram(out nint program, string source, string name,
        int headerCount, nint headers, nint headerNames);

    [LibraryImport(Compiler, EntryPoint = "nvrtcCompileProgram")]
    internal static partial int Compile(nint program, int optionCount, byte** options);

    [LibraryImport(Compiler, EntryPoint = "nvrtcGetProgramLogSize")]
    internal static partial int LogSize(nint program, out nuint size);

    [LibraryImport(Compiler, EntryPoint = "nvrtcGetProgramLog")]
    internal static partial int Log(nint program, byte* log);

    [LibraryImport(Compiler, EntryPoint = "nvrtcGetCUBINSize")]
    internal static partial int CodeSize(nint program, out nuint size);

    [LibraryImport(Compiler, EntryPoint = "nvrtcGetCUBIN")]
    internal static partial int Code(nint program, byte* code);

    [LibraryImport(Compiler, EntryPoint = "nvrtcDestroyProgram")]
    internal static partial int DestroyProgram(ref nint program);

    internal static void Check(int status, [CallerArgumentExpression(nameof(status))] string? operation = null)
    {
        if (status != 0)
        {
            throw new InvalidOperationException($"{operation} returned CUDA status {status}");
        }
    }

    internal static void CheckCompiler(int status, [CallerArgumentExpression(nameof(status))] string? operation = null)
    {
        if (status != 0)
        {
            throw new InvalidOperationException($"{operation} returned NVRTC status {status}");
        }
    }
}
