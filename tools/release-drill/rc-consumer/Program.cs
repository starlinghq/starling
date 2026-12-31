using Starlings.Models.E5;
using Starlings.Models.EmbeddingGemma2.Imaging.SkiaSharp;
using Starlings.Models.PaddleOcr;
using Starlings.Runtime.Onnx;

if (args[0] == "ocr")
{
    await PaddleOcrModelAssets.DownloadAsync();
    using var engine = PaddleOcrEngine.Create(PaddleOcrModelAssets.OpenLocal());
    var decoded = EmbeddingGemma2ImageDecoder.DecodeFile(args[1]);
    var lines = engine.Recognize(PaddleOcrImage.FromRgb24(decoded.Width, decoded.Height, decoded.Pixels.Span));
    foreach (var line in lines)
        Console.WriteLine($"{line.Text} ({line.Confidence:F3})");
    if (!lines.Select(line => line.Text).SequenceEqual(File.ReadAllLines(args[2])) ||
        lines.Any(line => !(line.Confidence >= 0.9f && line.Confidence <= 1f)))
        throw new InvalidDataException("Invoice mismatch against PaddleOcrTests");
}
else
{
    await E5ModelAssets.DownloadAsync();
    var files = E5ModelAssets.OpenLocal();
    using var encoder = E5Encoder.Create(files.ModelPath, new E5EncoderOptions
    {
        Session = new OnnxSessionOptions { ExpectedModelSha256 = E5ModelAssets.ModelSha256 },
    });
    var embedder = new E5TextEmbedder(E5Tokenizer.FromFile(files.TokenizerPath, E5ModelAssets.TokenizerSha256), encoder);
    var query = embedder.Embed(E5TextEmbedder.QueryPrefix + "how much protein should a female eat");
    Console.WriteLine($"E5 dimensions={query.Length}");
    if (query.Length != 384 || !query.All(float.IsFinite))
        throw new InvalidDataException("Invalid E5 embedding");
}
