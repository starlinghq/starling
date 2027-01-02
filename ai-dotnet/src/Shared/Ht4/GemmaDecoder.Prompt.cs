using System.Runtime.InteropServices;
using Starlings.Weights;

#if STARLINGS_CUDA
namespace Starlings.Runtime.Cuda;
#else
namespace Starlings.Runtime.Rocm;
#endif

internal sealed partial class GemmaDecoder
{
    private const int TileContext = 8192;
#if STARLINGS_CUDA
    private readonly nint _window;
#endif
    private readonly DeviceSpan _promptKeys, _promptValues, _probabilities;
    private readonly nint _cache, _queries, _products, _softmax, _values;

    [StructLayout(LayoutKind.Sequential)]
    private struct Prompt
    {
        internal nint Q, Key, Value, Output, Scores, A, B, V, Weights;
        internal int Rows, Position, Capacity, Dim, Kv, First, Length, Image;
    }

    private static int RoundTile(int n) => (n + 63) / 64 * 64;

    private bool Attend(in Step step)
    {
        int segment = 128;
#if STARLINGS_CUDA
        if (step.Width == sizeof(ushort) && step.Position < 128)
        {
            segment = 32;
        }
#endif
        if (step.Sequences != 0 || (step.Rows == 1 && (step.Position >= 128 || segment == 32)))
        {
            int count = step.Dim == 512 ? step.Position + 1 : Math.Min(step.Position + 1, Gemma4Unified.Window);
            var segmented = step;
            segmented.Outputs = (count + segment - 1) / segment;
            segmented.F = _segments.Address;
            _device.Enqueue(_segment, Heads, (uint)segmented.Outputs, segmented, (uint)step.Rows);
            if (segmented.Outputs > 1)
            {
                _device.Enqueue(_finish, Heads, 1, segmented, (uint)step.Rows);
            }

            return false;
        }

        int start = step.Dim == 512 ? 0 : Math.Max(0, step.Position - Gemma4Unified.Window + 1);
        int length = RoundTile(step.Position + step.Rows - start);
        if (_fullPrecision || _packedInput.Address == 0 || step.Rows < 16 || length > TileContext)
        {
            _device.Enqueue(_attention, Heads, (uint)step.Rows, step);
            return false;
        }

        var p = new Prompt
        {
            Q = step.A,
            Key = step.B,
            Value = step.C,
            Output = step.D,
            Scores = step.E,
            A = _packedInput.Address,
            B = _promptKeys.Address,
            V = _promptValues.Address,
            Weights = _probabilities.Address,
            Rows = step.Rows,
            Position = step.Position,
            Capacity = step.Capacity,
            Dim = step.Dim,
            Kv = step.Kv,
            First = start,
            Length = length,
            Image = step.Image,
        };
        uint rows = (uint)RoundTile(step.Rows);
#if STARLINGS_CUDA
        _device.Enqueue(_cache, (uint)(length * p.Dim / 2048), (uint)p.Kv, p);
#else
        _device.Enqueue(_cache, (uint)(length * p.Dim / 256), (uint)p.Kv, p);
#endif
        _device.Enqueue(_queries, rows * (uint)p.Dim / 256, Heads, p);
#if STARLINGS_CUDA
        if (_window != 0 && p.Dim == 256 && p.Image == 0 && p.Position >= 512 && p.Rows == rows)
        {
            _device.Enqueue(_window, rows / 16, Heads, p, block: 14 * 32);
        }
        else
#endif
        {
            _device.Enqueue(_products, (uint)length / 64, rows / 64, p, Heads, 128);
            _device.Enqueue(_softmax, rows, Heads, p);
        }

        _device.Enqueue(_values, (uint)p.Dim / 64, rows / 64, p, Heads, 128);
#if STARLINGS_CUDA
        return true;
#else
        return false;
#endif
    }
}
