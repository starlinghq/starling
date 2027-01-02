using Starlings.Weights;

#if STARLINGS_CUDA
namespace Starlings.Runtime.Cuda;
#else
namespace Starlings.Runtime.Rocm;
#endif

internal sealed partial class GemmaDecoder
{
    private readonly nint _mediaNorm, _mediaLinear;
    private readonly DeviceSpan _patch, _patchBias, _vision, _audio, _coordinates;
    private readonly Norm _ln1, _ln2, _posNorm;

    private readonly record struct Norm(DeviceSpan Scale, DeviceSpan Bias);

    internal void ForwardMedia(GemmaMedia media, int offset, int rows, int position, Span<float> logits,
        ReadOnlySpan<int> prefix = default, ReadOnlySpan<int> suffix = default)
    {
        const int Patch = 48 * 48 * 3;
        bool image = media.Token != GemmaMedia.AudioToken;
        int width = image ? Patch : 640;
        int total = prefix.Length + rows + suffix.Length;
        int first = prefix.Length;
        if (total != rows)
        {
            Span<int> tokens = stackalloc int[total];
            prefix.CopyTo(tokens);
            tokens.Slice(first, rows).Clear();
            suffix.CopyTo(tokens[(first + rows)..]);
            Embed(tokens);
        }

        _device.Upload(_q, media.Features.Slice(offset * width, rows * width));

        void Normalize(DeviceSpan input, int size, Norm norm = default, bool addCoordinates = false)
        {
            _device.Enqueue(_mediaNorm, (uint)rows, 1, new Step
            {
                A = input.Address,
                B = norm.Scale.Address,
                C = norm.Bias.Address,
                D = addCoordinates ? _coordinates.Address : 0,
                Width = size,
                Outputs = media.Columns,
            });
        }

        void Linear(DeviceSpan source, DeviceSpan weights, DeviceSpan dest, int size, DeviceSpan bias = default)
        {
            _device.Enqueue(_mediaLinear, Hidden / 8, (uint)(rows + 7) / 8, new Step
            {
                A = source.Address,
                B = weights.Address,
                C = dest.Address + (dest.Address == _state.Address ? first * Hidden * sizeof(float) : 0),
                D = bias.Address,
                Width = size,
                Rows = rows,
            });
        }

        if (image)
        {
            Normalize(_q, Patch, _ln1);
            Linear(_q, _patch, _input, Patch, _patchBias);
            Normalize(_input, Hidden, _ln2, addCoordinates: true);
            Normalize(_input, Hidden, _posNorm);
            Normalize(_input, Hidden);
            Linear(_input, _vision, _state, Hidden);
        }
        else
        {
            Normalize(_q, 640);
            Linear(_q, _audio, _state, 640);
        }

        // The low and high halves encode the first row and exclusive end
        // of a single bidirectional image region within this tile.
        int region = image ? first | ((first + rows) << 16) : 0;
        Evaluate(total, position, region, logits);
    }
}
