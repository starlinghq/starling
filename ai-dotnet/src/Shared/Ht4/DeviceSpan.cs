#if STARLINGS_CUDA
namespace Starlings.Runtime.Cuda;
#else
namespace Starlings.Runtime.Rocm;
#endif

internal enum DType { F32 = 1, F16 = 2, BF16 = 3, U8 = 8, I32 = 10 }

internal struct DeviceSpan
{
    internal nint Address;
    internal ulong Length;
    internal DType Dtype;
}
