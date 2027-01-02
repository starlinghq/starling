using System.Collections.Immutable;
using System.Buffers.Binary;
using System.IO.MemoryMappedFiles;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;

namespace Starlings.Weights;

// HGN1 v2, restricted to the layouts carried by the Qwen4 HT4 text checkpoint.
/// <summary>Immutable tensor directory entry. Offsets and byte counts are relative to the file.</summary>
public readonly record struct HgnTensor(string Name, uint Storage, ImmutableArray<int> Shape, long Offset, long Bytes,
    uint Checksum, uint Codec);

/// <summary>Read-only HGN1 v2 directory. Supports layouts used by the Qwen4 HT4 text profile.</summary>
/// <remarks>Use one owner at a time. Open only immutable files verified against a trusted asset lock.
/// XOR32 detects corruption. Slices skip checksum verification.</remarks>
public sealed class HgnFile : IDisposable
{
    private const int HeaderBytes = 104;
    private const int EntryBytes = 160;
    private readonly FileStream _stream;
    private MemoryMappedViewAccessor? _mapping;
    private readonly Dictionary<string, HgnTensor> _tensors = new(StringComparer.Ordinal);

    /// <summary>Opens the file and validates its directory and all byte ranges.</summary>
    public HgnFile(string path)
    {
        if (!BitConverter.IsLittleEndian)
        {
            throw new PlatformNotSupportedException("HGN requires a little-endian host.");
        }

        _stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1, FileOptions.RandomAccess);
        try
        {
            ReadIndex();
        }
        catch (OverflowException ex)
        {
            _stream.Dispose();
            throw new InvalidDataException("HGN size overflow.", ex);
        }
        catch
        {
            _stream.Dispose();
            throw;
        }
    }

    /// <summary>Number of tensors.</summary>
    public int Count => _tensors.Count;

    /// <summary>The validated entries, in directory order.</summary>
    public IEnumerable<HgnTensor> Tensors => _tensors.Values;

    // The verified, immutable n-gram file is large. Fault in only the pages
    // we touch instead of seeking and reading sixteen short slices per token.
    /// <summary>Enables demand-paged reads for large immutable files.</summary>
    public void MapTable()
    {
        ObjectDisposedException.ThrowIf(_stream.SafeFileHandle.IsClosed, this);
        if (_mapping is null)
        {
            using var file = MemoryMappedFile.CreateFromFile(_stream, null, 0,
                MemoryMappedFileAccess.Read, HandleInheritability.None, leaveOpen: true);
            _mapping = file.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
        }
    }

    /// <summary>Returns a tensor by its exact ordinal name.</summary>
    public HgnTensor this[string name] => _tensors.TryGetValue(name, out var tensor)
        ? tensor : throw new InvalidDataException($"Missing HGN tensor {name}.");

    private static long Int64(ReadOnlySpan<byte> data, int offset)
        => BinaryPrimitives.ReadInt64LittleEndian(data[offset..]);

    private static uint UInt32(ReadOnlySpan<byte> data, int offset)
        => BinaryPrimitives.ReadUInt32LittleEndian(data[offset..]);

    private static long Align(long offset) => checked(offset + 63) & ~63L;

    private void ReadIndex()
    {
        Span<byte> header = stackalloc byte[HeaderBytes];
        _stream.ReadExactly(header);
        long count = Int64(header, 8);
        if (!header[..4].SequenceEqual("HGN1"u8) || UInt32(header, 4) != 2 || count is < 1 or > 100_000
            || Int64(header, 16) != HeaderBytes || Int64(header, 32) != _stream.Length)
        {
            throw new InvalidDataException("Invalid HGN1 v2 header.");
        }

        long next = Align(HeaderBytes + (count * EntryBytes));
        if (next != Int64(header, 24) || next > _stream.Length)
        {
            throw new InvalidDataException("Invalid HGN table extent.");
        }

        Span<byte> entry = stackalloc byte[EntryBytes];
        for (int i = 0; i < count; ++i)
        {
            _stream.ReadExactly(entry);
            int length = entry[..96].IndexOf((byte)0);
            uint rank = UInt32(entry, 100);
            if (length <= 0 || entry[..length].IndexOfAnyExceptInRange((byte)33, (byte)126) >= 0 || rank is < 1 or > 4)
            {
                throw new InvalidDataException($"Invalid HGN tensor header at index {i}.");
            }

            var name = Encoding.ASCII.GetString(entry[..length]);
            int[] shape = new int[rank];
            long elements = 1;
            for (int j = 0; j < rank; ++j)
            {
                long d = Int64(entry, 104 + (8 * j));
                if (d is < 1 or > int.MaxValue)
                {
                    throw new InvalidDataException($"Invalid HGN shape for {name}.");
                }

                shape[j] = (int)d;
                elements = checked(elements * d);
            }

            var tensor = new HgnTensor(name, UInt32(entry, 96), [.. shape], Int64(entry, 136), Int64(entry, 144),
                UInt32(entry, 152), UInt32(entry, 156));
            int k = shape[^1];
            long expected = (tensor.Storage, tensor.Codec) switch
            {
                (0 or 2, 0) => checked(elements * 2),
                (1, 0) when name.StartsWith("mtp.spec_cost.", StringComparison.Ordinal) => checked(elements * 4),
                (1, 0) when rank == 1 && k == 1 && name.EndsWith(".layer_scalar", StringComparison.Ordinal) => 4,
                (Gemma4Unified.PackedStorage, 0) when rank == 2 && k % 32 == 0 => elements / 2,
                (4, 0) => checked(elements * 8),
                (5, 2) when k % 256 == 0 => checked(64 + (elements / 16 * 9)),
                (7, 0) when k % 64 == 0 => checked(elements / 16 * 17),
                (10, 0) => checked(elements + 4),
                (16, 0x1308) when rank >= 2 && shape[^2] % 128 == 0 && k % 128 == 0 => elements / 2,
                _ => throw new InvalidDataException($"Unsupported HGN layout for {name}."),
            };
            if (tensor.Offset != next || tensor.Bytes != expected || tensor.Bytes > _stream.Length - next
                || (expected & 3) != 0 || !_tensors.TryAdd(name, tensor))
            {
                throw new InvalidDataException($"Invalid HGN tensor extent or duplicate name {name}.");
            }

            next = Align(checked(next + expected));
        }

        if (next != _stream.Length)
        {
            throw new InvalidDataException("Unexpected HGN trailing bytes.");
        }
    }

    /// <summary>Checks every payload with bounded scratch space.</summary>
    public void Verify()
    {
        var buffer = GC.AllocateUninitializedArray<byte>(8 << 20);
        foreach (var t in _tensors.Values)
        {
            uint total = 0;
            for (long offset = 0; offset < t.Bytes; offset += buffer.Length)
            {
                var chunk = buffer.AsSpan(0, (int)Math.Min(t.Bytes - offset, buffer.Length));
                ReadSlice(t.Name, offset, chunk);
                total ^= Checksum(chunk);
            }

            if (total != t.Checksum)
            {
                throw new InvalidDataException($"HGN checksum mismatch for {t.Name}.");
            }
        }
    }

    /// <summary>Returns a checked copy of an entire tensor that fits in a managed array.</summary>
    public byte[] Read(string name)
    {
        HgnTensor t = this[name];
        var bytes = GC.AllocateUninitializedArray<byte>(checked((int)t.Bytes));
        ReadSlice(name, 0, bytes);
        if (Checksum(bytes) != t.Checksum)
        {
            throw new InvalidDataException($"HGN checksum mismatch for {name}.");
        }

        return bytes;
    }

    // Large, sparsely accessed tables are read by range after separate file-level verification.
    /// <summary>Reads a range relative to the tensor. The caller verifies the file before use.</summary>
    public void ReadSlice(string name, long offset, Span<byte> destination)
    {
        HgnTensor t = this[name];
        if (offset < 0 || offset > t.Bytes - destination.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(offset));
        }

        if (_mapping is not null)
        {
            ulong start = checked((ulong)(_mapping.PointerOffset + t.Offset + offset));
            _mapping.SafeMemoryMappedViewHandle.ReadSpan(start, destination);
            return;
        }

        long startOffset = t.Offset + offset;
        while (!destination.IsEmpty)
        {
            int read = RandomAccess.Read(_stream.SafeFileHandle, destination, startOffset);
            if (read == 0)
            {
                throw new EndOfStreamException();
            }

            destination = destination[read..];
            startOffset += read;
        }
    }

    private static uint Checksum(ReadOnlySpan<byte> bytes)
    {
        var words = MemoryMarshal.Cast<byte, uint>(bytes);
        var acc = Vector<uint>.Zero;
        foreach (var group in MemoryMarshal.Cast<uint, Vector<uint>>(words))
        {
            acc ^= group;
        }

        uint value = 0;
        for (int j = 0; j < Vector<uint>.Count; j++)
        {
            value ^= acc[j];
        }

        foreach (uint w in words[(words.Length - (words.Length % Vector<uint>.Count))..])
        {
            value ^= w;
        }

        return value;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        _mapping?.Dispose();
        _stream.Dispose();
    }
}
