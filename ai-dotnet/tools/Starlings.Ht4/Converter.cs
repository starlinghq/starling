using System.Runtime.InteropServices;
using System.Text;
using Starlings.Quantization;
using Starlings.Weights;

namespace Starlings.Ht4;

internal static class Converter
{
    internal static void Convert(string input, string output)
    {
        if (!BitConverter.IsLittleEndian || File.Exists(output) || Directory.Exists(output))
        {
            throw new InvalidOperationException("Use a little-endian host and a new output directory.");
        }

        var source = new Source(input);
        string temporary = Path.TrimEndingDirectorySeparator(Path.GetFullPath(output)) + ".partial-" + Guid.NewGuid().ToString("N");
        Directory.CreateDirectory(temporary);
        try
        {
            string tokenizer = TokenizerAsset.Prepare(input, temporary, source.Profile.Vocabulary);
            string target = Path.Combine(temporary, DenseBundle.Model);
            Write(source, target);
            foreach (var (name, hash) in source.Hashes)
            {
                if (hash != DenseBundle.Digest(Path.Combine(input, name)))
                {
                    throw new InvalidDataException($"Source changed during conversion: {name}.");
                }
            }

            var bundle = new DenseBundle(1, source.Profile, DenseBundle.Digest(target),
                tokenizer, source.Hashes);
            bundle.Save(temporary);
            _ = DenseBundle.Open(temporary);
            using (var file = new HgnFile(target))
            {
                file.Verify();
            }

            Directory.Move(temporary, output);
        }
        finally
        {
            if (Directory.Exists(temporary))
            {
                Directory.Delete(temporary, recursive: true);
            }
        }
    }

    private static void Write(Source source, string target)
    {
        using var stream = File.Create(target);
        using var header = new BinaryWriter(stream);
        var tensors = source.Profile.Tensors().ToArray();
        bool group32 = source.Profile.Family == Gemma4Unified.Group32;
        int count = tensors.Sum(t => !t.Quantized ? 1 : group32 ? 2 : 3);
        long entry = 104;
        long start = (entry + (count * 160) + 63) & ~63L;
        stream.Position = start;
        foreach (var t in tensors)
        {
            Console.Error.WriteLine(t.Name);
            if (t.Quantized && group32)
            {
                Add(t.Name, source.Packed(t.Name), t.Rows, t.Columns, Gemma4Unified.PackedStorage);
                HalfTensor(t.Name + "_scale", t.Rows, t.Columns / 32);
            }
            else if (t.Quantized)
            {
                var projection = Ht4Encoder.Encode(source.Read(t.Name), t.Rows, t.Columns);
                Add(t.Name, projection.Packed, projection.Right.Length, projection.Left.Length, 16);
                Add(t.Name[..^7] + ".suh", MemoryMarshal.AsBytes(projection.Left.AsSpan()), projection.Left.Length);
                Add(t.Name[..^7] + ".svh", MemoryMarshal.AsBytes(projection.Right.AsSpan()), projection.Right.Length);
            }
            else if (t.Rows == 1 && t.Columns == 0)
            {
                float[] scalar = source.Read(t.Name);
                if (!float.IsFinite(scalar[0]))
                {
                    throw new InvalidDataException($"Non-finite layer scalar {t.Name}.");
                }

                Add(t.Name, MemoryMarshal.AsBytes(scalar.AsSpan()), 1, storage: 1);
            }
            else
            {
                HalfTensor(t.Name, t.Rows, t.Columns);
            }
        }

        void HalfTensor(string name, int rows, int columns)
        {
            byte[] data = source.Binary16(name);
            foreach (Half value in MemoryMarshal.Cast<byte, Half>(data))
            {
                if (!Half.IsFinite(value))
                {
                    throw new InvalidDataException($"Non-finite binary16 tensor {name}.");
                }
            }

            Add(name, data, rows, columns);
        }

        long length = stream.Position;
        stream.SetLength(length);
        stream.Position = 0;
        header.Write("HGN1"u8);
        header.Write(2);
        header.Write((long)count);
        header.Write(104L);
        header.Write(start);
        header.Write(length);

        void Add(string name, ReadOnlySpan<byte> bytes, int rows, int columns = 0, uint storage = 2)
        {
            long offset = stream.Position;
            stream.Write(bytes);
            uint xor = 0;
            foreach (uint word in MemoryMarshal.Cast<byte, uint>(bytes))
            {
                xor ^= word;
            }

            stream.Position = entry;
            header.Write(Encoding.ASCII.GetBytes(name));
            stream.Position = entry + 96;
            header.Write(storage);
            header.Write(columns == 0 ? 1 : 2);
            header.Write((long)rows);
            header.Write((long)columns);
            stream.Position = entry + 136;
            header.Write(offset);
            header.Write((long)bytes.Length);
            header.Write(xor);
            header.Write(storage == 16 ? Quantization.Ht4.Codec : 0u);
            entry += 160;
            stream.Position = (offset + bytes.Length + 63) & ~63L;
        }
    }
}
