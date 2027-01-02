using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json;
using Starlings.Ht4;
using Starlings.Tokenizers;
using Starlings.Weights;
using Amd = Starlings.Runtime.Rocm.DenseSession;
using Nvidia = Starlings.Runtime.Cuda.DenseSession;

try
{
    switch (args)
    {
        case ["convert", var source, var output]:
            Converter.Convert(source, output);
            Verify(output);
            break;
        case ["reproduce", var inputRoot, var previous]:
            Verify(previous);
            var scratch = Directory.CreateTempSubdirectory("ht4-rebuild-");
            try
            {
                string rebuilt = Path.Combine(scratch.FullName, "copy");
                Converter.Convert(inputRoot, rebuilt);
                foreach (string asset in new[] { DenseBundle.Model, DenseBundle.Tokenizer, DenseBundle.Manifest })
                {
                    if (DenseBundle.Digest(Path.Combine(previous, asset)) != DenseBundle.Digest(Path.Combine(rebuilt, asset)))
                    {
                        throw new InvalidDataException($"Rebuilt {asset} differs from the original.");
                    }
                }

                Console.WriteLine("Reproduced all three bundle files byte for byte.");
            }
            finally
            {
                scratch.Delete(recursive: true);
            }

            break;
        case ["verify", var directory]:
            Verify(directory);
            break;
        case ["encode", var folder, var prompts]:
            _ = DenseBundle.Open(folder);
            var codec = Tokenizer.FromFile(Path.Combine(folder, DenseBundle.Tokenizer));
            var texts = JsonSerializer.Deserialize<string[]>(File.ReadAllBytes(prompts))!;
            Console.WriteLine(JsonSerializer.Serialize(texts.Select(text => codec.Encode(text, false).Ids.ToArray())));
            break;
        case ["run", "cuda" or "rocm", var model, var limit, var prompt]:
            int max = int.Parse(limit, CultureInfo.InvariantCulture);
            var tokenizer = Tokenizer.FromFile(Path.Combine(model, DenseBundle.Tokenizer));
            int[] input = [.. tokenizer.Encode(prompt, false).Ids];
            int capacity = checked(input.Length + max);
            using (var gpu = args[1] == "cuda" ? new Nvidia(model, capacity) : null)
            using (var apu = args[1] == "rocm" ? new Amd(model, capacity) : null)
            {
                var ids = gpu?.Generate(input, max) ?? apu!.Generate(input, max);
                Console.WriteLine(tokenizer.Decode(ids, true));
            }

            break;
        case ["logits" or "logits-f32", "cuda" or "rocm", var bundle, var inputs, var target]:
            var batches = JsonSerializer.Deserialize<int[][]>(File.ReadAllBytes(inputs))!;
            int context = batches.Max(t => t.Length);
            using (var gpu = args[1] == "cuda" ? new Nvidia(bundle, context, null, args[0] == "logits-f32") : null)
            using (var apu = args[1] == "rocm" ? new Amd(bundle, context, null, args[0] == "logits-f32") : null)
            using (var stream = new FileStream(target, FileMode.CreateNew, FileAccess.Write))
            {
                var result = new float[(gpu?.Profile ?? apu!.Profile).Vocabulary];
                foreach (var tokens in batches)
                {
                    gpu?.Reset();
                    apu?.Reset();
                    gpu?.Forward(tokens, result);
                    apu?.Forward(tokens, result);
                    stream.Write(MemoryMarshal.AsBytes(result.AsSpan()));
                }
            }

            break;
        default:
            Console.Error.WriteLine("""
                convert SOURCE_DIRECTORY NEW_BUNDLE
                verify BUNDLE
                reproduce SOURCE_DIRECTORY BUNDLE
                encode BUNDLE PROMPTS.json
                run cuda|rocm BUNDLE MAX_NEW_TOKENS RAW_PROMPT
                logits|logits-f32 cuda|rocm BUNDLE PROMPT_ID_ARRAYS.json NEW_LOGITS.f32
                """);
            return 2;
    }

    return 0;
}
catch (Exception error) when (error is not OutOfMemoryException)
{
    Console.Error.WriteLine(error.Message);
    return 1;
}

static void Verify(string root)
{
    var bundle = DenseBundle.Open(root);
    using var file = new HgnFile(Path.Combine(root, DenseBundle.Model));
    file.Verify();
    _ = Tokenizer.FromFile(Path.Combine(root, DenseBundle.Tokenizer));
    string digest = DenseBundle.Digest(Path.Combine(root, DenseBundle.Manifest));
    Console.WriteLine($"{bundle.Profile.Family} {file.Count} tensors, ht4.json SHA-256 {digest}");
}
