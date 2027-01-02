using System.Text;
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

/// <summary>Experimental kernel ABI for Qwen4 HT4. Pin the exact package version when using raw kernel images.</summary>
public static class Qwen4Kernels
{
    /// <summary>Compiles the embedded kernel suite for the selected architecture.
    /// Advanced hosts can load this image into their own module and stream.</summary>
    public static byte[] Compile() => Compile(false);

    internal static unsafe byte[] Compile(bool dense)
    {
        const string Resource = "strix.hip";
        using var source = new StreamReader(typeof(DeviceSession).Assembly.GetManifestResourceStream(Resource)!);
        using var model = new StreamReader(typeof(DeviceSession).Assembly.GetManifestResourceStream("qwen4.hip")!);
        using var mtp = new StreamReader(typeof(DeviceSession).Assembly.GetManifestResourceStream("mtp.hip")!);
#if STARLINGS_CUDA
        using var header = new StreamReader(typeof(DeviceSession).Assembly.GetManifestResourceStream("cuda.cu")!);
        string code = header.ReadToEnd() + "\n" + source.ReadToEnd() + "\n" + model.ReadToEnd() + "\n" + mtp.ReadToEnd();
        byte[] architecture = Encoding.ASCII.GetBytes(Architecture() + "\0");
#else
        using var tiles = new StreamReader(typeof(DeviceSession).Assembly.GetManifestResourceStream("tiles.hip")!);
        string code = source.ReadToEnd() + "\n" + model.ReadToEnd() + "\n" + mtp.ReadToEnd() + "\n" + tiles.ReadToEnd();
        ReadOnlySpan<byte> architecture = "--gpu-architecture=gfx1151"u8;
#endif
        if (dense)
        {
            using var decoder = new StreamReader(typeof(DeviceSession).Assembly.GetManifestResourceStream("dense.hip")!);
            code += "\n" + decoder.ReadToEnd();
            using var gemma = new StreamReader(typeof(DeviceSession).Assembly.GetManifestResourceStream("gemma.hip")!);
            code += "\n" + gemma.ReadToEnd();
            using var i4 = new StreamReader(typeof(DeviceSession).Assembly.GetManifestResourceStream("gemma_i4.hip")!);
            code += "\n" + i4.ReadToEnd();
            using var prompt = new StreamReader(typeof(DeviceSession).Assembly.GetManifestResourceStream("gemma_prompt.hip")!);
            code += "\n" + prompt.ReadToEnd();
        }

        CheckCompiler(CreateProgram(out nint program, code, Resource, 0, 0, 0));
        try
        {
            fixed (byte* arch = architecture, standard = "-std=c++17"u8)
            {
                byte** options = stackalloc byte*[2] { arch, standard };
                int result = DeviceNative.Compile(program, 2, options);
                if (result != 0)
                {
                    CheckCompiler(LogSize(program, out nuint size));
                    var log = new byte[checked((int)size)];
                    fixed (byte* p = log)
                    {
                        CheckCompiler(Log(program, p));
                    }

                    throw new InvalidOperationException($"Device compiler status {result}: {Encoding.UTF8.GetString(log).TrimEnd('\0')}");
                }
            }

            CheckCompiler(CodeSize(program, out nuint length));
            var image = GC.AllocateUninitializedArray<byte>(checked((int)length));
            fixed (byte* p = image)
            {
                CheckCompiler(Code(program, p));
                return image;
            }
        }
        finally
        {
            CheckCompiler(DestroyProgram(ref program));
        }
    }

    /// <summary>Compiles, launches and checks all 65,536 pk16 states against the portable decoder.
    /// Also checks that device packing observes completed weight uploads. Returns the device name. Requires no model files.</summary>
    public static string ValidateDevice()
    {
        using var device = new DeviceSession();
        var output = device.Allocate(65536, DType.F32);
        device.Enqueue(device.Lookup("ht4_codebook"), 256, 1, output.Address);
        var states = new float[65536];
        device.Download<float>(output, states);
        for (int i = 0; i < states.Length; i++)
        {
            if (states[i] != Quantization.Ht4.DecodeState((ushort)i))
            {
                throw new InvalidDataException($"HT4 device mismatch at state {i}.");
            }
        }

        // Match a 4096 x 2048 HT4 upload. A decoder-only check cannot catch a race
        // between a staged host copy and the first in-place kernel on another stream.
        const int Words = 1 << 20;
        var packed = device.Allocate(Words, DType.I32);
        var words = new int[Words];
        for (int i = 0; i < words.Length; i++)
        {
            words[i] = i;
        }

        device.Upload<int>(packed, words);
        device.Enqueue(device.Lookup("pair_weights"), Words / 256, 1, packed.Address);
        device.Download<int>(packed, words);
        for (int i = 0; i < words.Length; i++)
        {
            int source = (i & ~31) + ((i & 31) / 2) + ((i & 1) * 16);
            if (words[i] != source)
            {
                throw new InvalidDataException($"HT4 device packing mismatch at word {i}.");
            }
        }

        return device.DeviceName;
    }
}
