using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Starlings.Weights;

namespace Starlings.Quantization.Tests;

public sealed class Ht4Tests
{
    [Fact]
    public void FullCodebookMatchesPublishedPk16Digest()
    {
        float[] entries = [.. Enumerable.Range(0, 65536).Select(i => Ht4.DecodeState((ushort)i))];
        Assert.Equal("ade0660331911cce1d09f12e9d687a91092e28755a67308db6535ef8ebdb1b9c",
            Convert.ToHexStringLower(SHA256.HashData(MemoryMarshal.AsBytes(entries.AsSpan()))));
    }

    [Fact]
    public void DecodeWrapsAcrossTheLastWordInDeviceOrder()
    {
        var packed = new byte[128];
        BinaryPrimitives.WriteUInt32LittleEndian(packed, 0x12345678);
        BinaryPrimitives.WriteUInt32LittleEndian(packed.AsSpan(124), 0x89abcdef);
        var weights = new float[256];
        Ht4.Decode(packed, weights);
        Assert.Equal(Ht4.DecodeState(0xdef1), weights[0]);
        Assert.Equal(Ht4.DecodeState(0xef12), weights[1]);
        Assert.Equal(Ht4.DecodeState(0x5678), weights[7]);
        Assert.Equal(Ht4.DecodeState(0x6780), weights[8]);
        Assert.Equal(Ht4.DecodeState(0xcdef), weights[255]);
        Assert.Throws<ArgumentException>(() => Ht4.Decode(packed, weights.AsSpan(1)));
    }

    [Fact]
    public void EncoderScoresActualCircularStream()
    {
        var a = new byte[128];
        var b = new byte[128];
        float[] values = [.. Enumerable.Range(0, 256).Select(i => MathF.Sin(i * 0.1f))];
        Ht4.Encode(values, a);
        Ht4.Encode(values, b);
        Assert.Equal(a, b);
        var decoded = new float[256];
        Ht4.Decode(a, decoded);
        Assert.InRange(values.Zip(decoded, (x, y) => (x - y) * (x - y)).Average(), 0, 0.05f);
        values[0] = float.NaN;
        Assert.Throws<ArgumentException>(() => Ht4.Encode(values, a));
        Assert.Throws<ArgumentException>(() => Ht4.Encode(decoded, a.AsSpan(1)));
    }

    [Fact]
    public void TransformIsAnInvolutionWithinEachBlock()
    {
        float[] values = [.. Enumerable.Range(0, 256).Select(i => MathF.Sin(i))];
        float[] copy = [.. values];
        Ht4.Transform(copy);
        Assert.Equal(values[..128].Sum() / MathF.Sqrt(128), copy[0], 5);
        Ht4.Transform(copy);
        Assert.All(copy, (value, i) => Assert.InRange(MathF.Abs(values[i] - value), 0, 0.000001f));
        Assert.Throws<ArgumentException>(() => Ht4.Transform(copy.AsSpan(1)));
    }

    [Fact]
    public void PackingPreservesWholeTilesAndExpertBoundaries()
    {
        byte[] source = [.. Enumerable.Range(0, 12).SelectMany(i => Enumerable.Repeat((byte)i, 1024))];
        var packed = Ht4.InterleaveBands(source, 256, 48, 2);
        byte[] order = [0, 3, 1, 4, 2, 5, 6, 9, 7, 10, 8, 11];
        for (int i = 0; i < order.Length; ++i)
        {
            Assert.False(packed.AsSpan(i * 1024, 1024).ContainsAnyExcept(order[i]));
        }

        Assert.Throws<ArgumentException>(() => Ht4.InterleaveBands(source, 256, 48, 1));
        Assert.Throws<ArgumentException>(() => Ht4.InterleaveBands(source, 255, 48, 2));
    }

    [Fact]
    public void ReadIndexSliceAndVerifyMappedAndUnmapped()
    {
        using var folder = new TempFolder();
        var root = folder.Root;
        string path = Path.Combine(root.FullName, "valid.hgn");
        File.WriteAllBytes(path, Fixture());
        using var file = new HgnFile(path);
        var tensor = Assert.Single(file.Tensors);
        Assert.Equal("dense.weight", tensor.Name);
        Assert.Equal(Ht4.Codec, tensor.Codec);
        Assert.Equal([128, 128], tensor.Shape.ToArray());
        var bytes = file.Read(tensor.Name);
        Assert.Equal(17, bytes[0]);
        file.Verify();
        file.MapTable();
        file.MapTable();
        file.Verify();
        var slice = new byte[4];
        file.ReadSlice(tensor.Name, bytes.Length - 4, slice);
        Assert.Equal(bytes[^4..], slice);
        Assert.Throws<ArgumentOutOfRangeException>(() => file.ReadSlice(tensor.Name, -1, slice));
        Assert.Throws<ArgumentOutOfRangeException>(() => file.ReadSlice(tensor.Name, bytes.Length - 3, slice));
        Assert.Throws<InvalidDataException>(() => file.Read("unknown"));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(8)]
    [InlineData(24)]
    [InlineData(104 + 96)]
    [InlineData(104 + 100)]
    [InlineData(104 + 104)]
    [InlineData(104 + 136)]
    [InlineData(104 + 144)]
    [InlineData(104 + 156)]
    public void RejectsMalformedDirectory(int offset)
    {
        using var folder = new TempFolder();
        var root = folder.Root;
        var data = Fixture();
        data[offset] ^= 0xff;
        string path = Path.Combine(root.FullName, "bad.hgn");
        File.WriteAllBytes(path, data);
        Assert.Throws<InvalidDataException>(() => new HgnFile(path));
    }

    [Fact]
    public void RejectsCorruptPayloadBeforeGpuUse()
    {
        using var folder = new TempFolder();
        var root = folder.Root;
        string path = Path.Combine(root.FullName, "qwen4-35b-a3b-abliterated.hgn");
        var data = Fixture();
        data[^1] ^= 0xff;
        File.WriteAllBytes(path, data);
        using var file = new HgnFile(path);
        Assert.Throws<InvalidDataException>(file.Verify);
        Assert.Throws<InvalidDataException>(() => file.Read("dense.weight"));
        Assert.Throws<InvalidDataException>(() => new Runtime.Rocm.Qwen4Session(root.FullName));
        Assert.Throws<InvalidDataException>(() => new Runtime.Cuda.Qwen4Session(root.FullName));
    }

    [Fact]
    public void SymmetricGroup32RequiresWholeGroupsAndNoHt4Codec()
    {
        using var folder = new TempFolder();
        string path = Path.Combine(folder.Root.FullName, "group.hgn");
        var data = Fixture();
        var entry = data.AsSpan(104, 160);
        BinaryPrimitives.WriteUInt32LittleEndian(entry[96..], Gemma4Unified.PackedStorage);
        File.WriteAllBytes(path, data);
        Assert.Throws<InvalidDataException>(() => new HgnFile(path));

        BinaryPrimitives.WriteUInt32LittleEndian(entry[156..], 0);
        File.WriteAllBytes(path, data);
        using (var file = new HgnFile(path))
        {
            file.Verify();
            var tensor = Assert.Single(file.Tensors);
            Assert.Equal(8192L, tensor.Bytes);
            Assert.Equal(Gemma4Unified.PackedStorage, tensor.Storage);
        }

        // Preserve the total extent while splitting a scale group.
        BinaryPrimitives.WriteInt64LittleEndian(entry[104..], 1024);
        BinaryPrimitives.WriteInt64LittleEndian(entry[112..], 16);
        File.WriteAllBytes(path, data);
        Assert.Throws<InvalidDataException>(() => new HgnFile(path));
    }

    private sealed class TempFolder : IDisposable
    {
        public DirectoryInfo Root { get; } = Directory.CreateTempSubdirectory();

        public void Dispose() => Root.Delete(recursive: true);
    }

    private static byte[] Fixture()
    {
        var data = new byte[320 + 8192];
        "HGN1"u8.CopyTo(data);
        data[4] = 2;
        data[8] = 1;
        data[16] = 104;
        BinaryPrimitives.WriteInt64LittleEndian(data.AsSpan(24), 320);
        BinaryPrimitives.WriteInt64LittleEndian(data.AsSpan(32), data.Length);
        var entry = data.AsSpan(104, 160);
        "dense.weight"u8.CopyTo(entry);
        entry[96] = 16;
        entry[100] = 2;
        entry[104] = entry[112] = 128;
        BinaryPrimitives.WriteInt64LittleEndian(entry[136..], 320);
        BinaryPrimitives.WriteInt64LittleEndian(entry[144..], 8192);
        entry[152] = 17 ^ 23;
        BinaryPrimitives.WriteUInt32LittleEndian(entry[156..], Ht4.Codec);
        data[320] = 17;
        data[^4] = 23;
        return data;
    }
}
