using System.Collections.Immutable;
using System.Security.Cryptography;

#if STARLINGS_CUDA
namespace Starlings.Runtime.Cuda;
#else
namespace Starlings.Runtime.Rocm;
#endif

// One immutable profile. Check every required file before initializing a device.
internal static class Qwen4Assets
{
    internal const string Name = "qwen4-35b-a3b-abliterated";
    internal const string Model = Name + ".hgn";
    internal const string Table = Name + "-ngram.hgn";
    internal const string Draft = "qwen4-35b-a3b-drafter-v2.hgn";
    internal const string DraftHash = "db6da154237b1f6e4b33234ac9cbc62bc2052389c6d99ce3b0fdbefbc42b5d2c";
    internal const string ModelHash = "b1316f17e622439b1f1e004296c69e53b026055f1816e80210478f66ac39f49e";
    internal const string TableHash = "d9e6c9e3bd94bdba3be9e8e03bb2f45377a6e31ee74760b0e98b54bcdc2d6fd4";
    internal const int VerifyRows = 10;
    internal static bool CompactDraft => true;

    // One dense recurrent state, plus two banks of nine rank-one updates.
    internal static int DeltaFloats(bool drafting) =>
        (32 * 128 * 128) + (drafting ? 2 * (VerifyRows - 1) * 8192 : 0);

    internal const int ConvRing = 16;
    internal const int Blocks = 1024;
    internal const int BlockSize = 16;
#if STARLINGS_CUDA
    internal static bool Tiles => false;
#else
    internal static bool Tiles => true;
#endif
    internal static bool LongOnly => true;
    internal const int TileLimit = 512;
    internal static int TokensPerStep => Tiles ? TileLimit : 32;
    internal static int IndexRing => 2 * TokensPerStep;

    internal static ImmutableArray<byte> Digest(string path)
    {
        using var stream = File.OpenRead(path);
        return ImmutableArray.Create(SHA256.HashData(stream));
    }

    internal static bool Matches(string path, string digest) => Digest(path).AsSpan().SequenceEqual(Convert.FromHexString(digest));
}
