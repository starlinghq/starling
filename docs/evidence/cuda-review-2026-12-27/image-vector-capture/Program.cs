using System.Text.Json;
using Starlings.Models.EmbeddingGemma2;
using Starlings.Runtime.Onnx;

int cycles = args.Length > 0 ? int.Parse(args[0], System.Globalization.CultureInfo.InvariantCulture) : 30;
bool deadline = args.Length <= 1 || args[1] == "deadline";
var files = EmbeddingGemma2ModelAssets.OpenLocalImageAssets();
var images = Enumerable.Range(0, 12).Select(Image).ToArray();
var longBatch = Enumerable.Range(3, 6).Select(Image).ToArray();
float[][]? baseline = null;
for (int cycle = 0; cycle < cycles; cycle++)
{
    using var e = EmbeddingGemma2MultimodalEmbedder.Create(files, new EmbeddingGemma2MultimodalOptions
    {
        Session = new OnnxSessionOptions { Provider = OnnxExecutionProvider.Cuda, ComputeModelSha256 = false },
        VerifyModelSha256 = false,
    });
    baseline ??= images.Select(x => e.Embed(x)).ToArray();
    var results = new float[4][];
    int next = -1;
    var workers = Enumerable.Range(0, 2).Select(worker => Task.Run(() =>
    {
        int k;
        while ((k = Interlocked.Increment(ref next)) < (deadline ? 5 : 4))
        {
            if (k == 4)
            {
                using var cts = new CancellationTokenSource(5 + (cycle * 37 % 146));
                try { e.EmbedBatch(longBatch, cts.Token); }
                catch (OperationCanceledException) when (cts.IsCancellationRequested) { }
            }
            else
            {
                var result = e.Embed(images[k]);
                results[k] = result;
                Compare(cycle, "concurrent/global", k, result, baseline[k]);
            }
        }
    })).ToArray();
    Task.WaitAll(workers);
    if (results.Where((result, i) => Max(result, baseline[i]) > 1e-4).Any())
    {
        for (int i = 0; i < results.Length; i++)
        {
            var after = e.Embed(images[i]);
            Compare(cycle, "after/global", i, after, baseline[i]);
            Compare(cycle, "after/concurrent", i, after, results[i]);
        }
    }
    GC.Collect();
    GC.WaitForPendingFinalizers();
}

static void Compare(int cycle, string phase, int input, float[] actual, float[] expected)
{
    double max = Max(actual, expected);
    Console.WriteLine(JsonSerializer.Serialize(new
    {
        cycle, phase, input, max_abs = max, failed = max > 1e-4,
        actual = max > 1e-4 ? actual : null,
        expected = max > 1e-4 ? expected : null,
    }));
}

static double Max(float[] actual, float[] expected) => actual.Zip(expected, (a, b) => Math.Abs((double)a - b)).Max();

static EmbeddingGemma2Image Image(int input)
{
    int w = 96 + (input * 37 % 160), h = 80 + (input * 53 % 144);
    var rgb = new byte[w * h * 3];
    for (int y = 0; y < h; y++)
    {
        for (int x = 0; x < w; x++)
        {
            int o = ((y * w) + x) * 3;
            rgb[o] = (byte)((x * 255 / w) ^ (input * 17));
            rgb[o + 1] = (byte)(y * 255 / h);
            rgb[o + 2] = (byte)(((x / (4 + input)) + (y / 8)) % 2 == 0 ? 200 : 40);
        }
    }
    return EmbeddingGemma2Image.FromRgb24(w, h, rgb);
}
