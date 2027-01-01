using Starlings.Acquisition;
using Starlings.Models.QwenChat;
using Starlings.Models.E5;
using SkiaSharp;
using Starlings.Models.Gliner2;
using Starlings.Models.PaddleOcr;
using Starlings.Runtime.Onnx;

if (args[0] == "qwen4")
{
    string[] variants = ["frost3", "frost3.5", "frost4", "ht4-abliterated", "ud-q6-k-xl", "q8-0", "bf16"];
    if (Qwen4Bundle.All.Count != variants.Length)
        throw new InvalidDataException("Unexpected Qwen4 bundle count");
    foreach (var variant in variants)
    {
        var bundle = Qwen4Bundle.FromId("qwen4-35b-a3b-" + variant);
        var packaged = ModelAssetLock.Load(Path.Combine(args[1], bundle.Id + ".checkpoint.lock.json"));
        if (bundle.Lock.ToJson() != packaged.ToJson() || bundle.Lock.Name != bundle.Id)
            throw new InvalidDataException($"Embedded and packaged locks differ for {bundle.Id}");
        Console.WriteLine($"{bundle.Id} {bundle.Lock.Revision} {bundle.Lock.TotalSize} bytes");
    }
}
else if (args[0] == "ocr")
{
    await PaddleOcrModelAssets.DownloadAsync();
    using var engine = PaddleOcrEngine.Create(PaddleOcrModelAssets.OpenLocal());
    using var codec = SKCodec.Create(args[1]);
    using var decoded = SKBitmap.Decode(codec,
        new SKImageInfo(codec.Info.Width, codec.Info.Height, SKColorType.Rgba8888, SKAlphaType.Unpremul));
    var lines = engine.Recognize(PaddleOcrImage.FromRgba32(decoded.Width, decoded.Height, decoded.GetPixelSpan(), decoded.RowBytes));
    foreach (var line in lines)
        Console.WriteLine($"{line.Text} ({line.Confidence:F3})");
    if (!lines.Select(line => line.Text).SequenceEqual(File.ReadAllLines(args[2])) ||
        lines.Any(line => !(line.Confidence >= 0.9f && line.Confidence <= 1f)))
        throw new InvalidDataException("Invoice mismatch against PaddleOcrTests");
}
else if (args[0] == "gliner2")
{
    await Gliner2ModelAssets.DownloadAsync();
    using var extractor = Gliner2EntityExtractor.Create(Gliner2ModelAssets.OpenLocal());
    // The Gliner2Ner sample and its release-drill checks, on the same graph as the receipt consumer.
    var results = extractor.ExtractBatch(
        ["Apple CEO Tim Cook announced the iPhone 15 in Cupertino on September 12, 2023.",
         "Marie Curie won the Nobel Prize in Physics in 1903 together with Pierre Curie"],
        ["person", "organization", "location", "date", "product"], 0.5f);
    var entities = results.SelectMany(r => r.Entities).Select(e => $"{e.Label}: {e.Text} [{e.Start}, {e.End})").ToArray();
    foreach (var entity in entities)
        Console.WriteLine(entity);
    foreach (string expected in new[] { "organization: Apple [0, 5)", "person: Tim Cook [10, 18)",
        "location: Cupertino [46, 55)", "person: Marie Curie [0, 11)", "person: Pierre Curie [" })
        if (!entities.Any(e => e.StartsWith(expected, StringComparison.Ordinal)))
            throw new InvalidDataException($"Missing GLiNER2 entity {expected}");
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
