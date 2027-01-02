#if STARLINGS_CUDA
using static Starlings.Runtime.Cuda.DeviceNative;
#else
using static Starlings.Runtime.Rocm.DeviceNative;
#endif

#if STARLINGS_CUDA
namespace Starlings.Runtime.Cuda;
#else
namespace Starlings.Runtime.Rocm;
#endif

// Own one device, module and stream. The caller drives this from a single thread.
// All device allocations belong to this session. Synchronize before host reads or reclamation.
internal sealed unsafe partial class DeviceSession : IDisposable
{
    private readonly Dictionary<nint, (DType Type, ulong Length)> _allocations = [];
    private readonly int _owner = Environment.CurrentManagedThreadId;
    private nint _stream;
    private nint _module;

    internal string DeviceName { get; }

    internal DeviceSession(bool dense = false)
    {
        if (!OperatingSystem.IsLinux() || !Environment.Is64BitProcess || !BitConverter.IsLittleEndian)
        {
            throw new PlatformNotSupportedException("In-process inference requires 64-bit little-endian Linux.");
        }

        Check(GetDeviceCount(out int count));
        if (count != 1)
        {
            throw new InvalidOperationException("Expose exactly one compatible device to the process.");
        }

        AcquireDevice();
        try
        {
            byte* name = stackalloc byte[256];
            Check(GetDeviceName(name, 256, 0));
            DeviceName = System.Runtime.InteropServices.Marshal.PtrToStringUTF8((nint)name)!;
            Check(StreamCreate(out _stream, StreamFlags));
            _module = Build(dense);
            _htIn = Lookup("ht4_input");
            _mixRotate = Lookup("mix_rotate");
            _htJoint = new nint[Qwen4.VerifyRows - 1];
            _htDense = new nint[Qwen4.VerifyRows - 1];
            for (int rows = 2; rows <= Qwen4.VerifyRows; ++rows)
            {
                _htJoint[rows - 2] = Lookup(FormattableString.Invariant($"ht4_joint{rows}"));
                _htDense[rows - 2] = Lookup(FormattableString.Invariant($"ht4_dense{rows}"));
            }

            _htScatter = Lookup("ht4_scatter");
            _pairWeights = Lookup("pair_weights");
            _htDot = Lookup("ht4_dot");
            _htGrouped = Lookup("ht4_grouped");
            _htVerifyGroup = Lookup("ht4_verify_group");
            _htGateGrid = Lookup("ht4_gate_grid");
            _htDownGrid = Lookup("ht4_down_grid");
            _finishExperts = Lookup("finish_experts");
            _htGateBoth = Lookup("ht4_gate_both");
            _htWmma = Qwen4Assets.Tiles ? Lookup("ht4_wmma") : 0;
            _htPrompt = Lookup("ht4_prompt");
            _htOut = Lookup("ht4_output");
            _deltaInputs = Lookup("delta_inputs");
            _deltaRotate = Lookup("delta_rotate");
            _routeScale = Lookup("route_scale");
            _bundle = Lookup("bundle");
            _windowPlan = Lookup("window_plan");
            _promptPlan = Lookup("prompt_plan");
        }
        catch
        {
            if (_stream == 0)
            {
                ReleaseDevice();
            }
            else
            {
                Dispose();
            }

            throw;
        }
    }

    private static nint Build(bool dense)
    {
        byte[] image = Qwen4Kernels.Compile(dense);
        fixed (byte* p = image)
        {
            Check(Load(out nint module, p));
            return module;
        }
    }

    internal nint Lookup(string name)
    {
        Check(Function(out nint function, _module, name));
        return function;
    }

    private void CheckOwner()
    {
        if (Environment.CurrentManagedThreadId != _owner)
        {
            throw new InvalidOperationException("GPU session used from another thread.");
        }

        ObjectDisposedException.ThrowIf(_stream == 0, this);
    }

    private static nuint Width(DType dtype) => dtype switch
    {
        DType.U8 => 1,
        DType.F16 or DType.BF16 => 2,
        DType.F32 or DType.I32 => 4,
        _ => throw new ArgumentOutOfRangeException(nameof(dtype)),
    };

    internal DeviceSpan Allocate(ulong length, DType dtype)
    {
        CheckOwner();
        ArgumentOutOfRangeException.ThrowIfZero(length);
        nuint bytes = checked((nuint)length * Width(dtype));
        Check(Alloc(out nint address, bytes));
        _allocations.Add(address, (dtype, length));
        return new DeviceSpan { Address = address, Length = length, Dtype = dtype };
    }

    // Used after a synchronous upload-time conversion. Only complete owned
    // allocations can be retired, never a subspan or a borrowed pointer.
    internal void Retire(in DeviceSpan span)
    {
        CheckOwner();
        Need(span, span.Dtype, span.Length);
        if (_allocations[span.Address].Length != span.Length)
        {
            throw new ArgumentException("Expected an entire device allocation.", nameof(span));
        }

        Check(Synchronize(_stream));
        Check(Free(span.Address));
        _allocations.Remove(span.Address);
    }

    private void Need(in DeviceSpan span, DType dtype, ulong length)
    {
        if (span.Dtype != dtype || span.Length < length || !_allocations.TryGetValue(span.Address, out var allocation)
            || allocation.Type != dtype || span.Length > allocation.Length)
        {
            throw new ArgumentException("Invalid device buffer type, length or owner.", nameof(span));
        }
    }

    internal void Upload<T>(in DeviceSpan span, ReadOnlySpan<T> data) where T : unmanaged
    {
        CheckTransfer<T>(span, data.Length);
        fixed (T* p = data)
        {
            Check(Copy(span.Address, (nint)p, checked((nuint)data.Length * (nuint)sizeof(T)), 1));
        }
    }

    internal void Download<T>(in DeviceSpan span, Span<T> target) where T : unmanaged
    {
        CheckTransfer<T>(span, target.Length);
        fixed (T* p = target)
        {
            Check(Copy((nint)p, span.Address, checked((nuint)target.Length * (nuint)sizeof(T)), 2));
        }
    }

    private void CheckTransfer<T>(in DeviceSpan span, int length) where T : unmanaged
    {
        CheckOwner();
        Need(span, span.Dtype, checked((ulong)length));
        if ((nuint)sizeof(T) != Width(span.Dtype))
        {
            throw new ArgumentException("Device element size mismatch.", nameof(span));
        }

        Check(Synchronize(_stream));
    }

    internal void Enqueue<T>(nint function, uint gridX, uint gridY, T args, uint gridZ = 1, uint block = 256) where T : unmanaged
    {
        void* parameter = &args;
        Check(Launch(function, gridX, gridY, gridZ, block, 1, 1, 0, _stream, &parameter, null));
    }

    public void Dispose()
    {
        if (_stream == 0)
        {
            return;
        }

        CheckOwner();
        int status = Synchronize(_stream);
        foreach (nint address in _allocations.Keys)
        {
            int error = Free(address);
            status = status == 0 ? error : status;
        }

        _allocations.Clear();
        int unload = _module != 0 ? Unload(_module) : 0;
        int destroy = StreamDestroy(_stream);
        _module = _stream = 0;
        ReleaseDevice();
        Check(status);
        Check(unload);
        Check(destroy);
    }
}
