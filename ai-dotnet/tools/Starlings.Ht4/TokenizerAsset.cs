using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Starlings.Tokenizers;
using Starlings.Weights;

namespace Starlings.Ht4;

internal static class TokenizerAsset
{
    internal static string Prepare(string input, string temporary, int vocabulary)
    {
        string path = Path.Combine(temporary, DenseBundle.Tokenizer);
        byte[] source = File.ReadAllBytes(Path.Combine(input, DenseBundle.Tokenizer));
        var json = JsonNode.Parse(source, documentOptions: new() { AllowDuplicateProperties = false })!.AsObject();

        // SmolLM2 uses Digits(individual_digits=true) before ByteLevel. Express
        // precisely that operation as disjoint, isolated literal splits. No regex
        // approximation and no change to the BPE table, merges or special IDs.
        if (json["pre_tokenizer"]?["pretokenizers"] is JsonArray { Count: 2 } stages &&
            stages[0] is JsonObject { Count: 2 } first && (string?)first["type"] == "Digits" &&
            (bool?)first["individual_digits"] == true && (string?)stages[1]?["type"] == "ByteLevel")
        {
            var expanded = new JsonArray();
            for (int i = 0; i <= 0x10ffff; i++)
            {
                if (Rune.TryCreate(i, out var r) && Rune.IsNumber(r))
                {
                    expanded.Add(new JsonObject
                    {
                        ["type"] = "Split", ["pattern"] = new JsonObject { ["String"] = r.ToString() },
                        ["behavior"] = "Isolated", ["invert"] = false,
                    });
                }
            }

            expanded.Add(stages[1]!.DeepClone());
            json["pre_tokenizer"]!["pretokenizers"] = expanded;
            source = JsonSerializer.SerializeToUtf8Bytes(json);
        }

        File.WriteAllBytes(path, source);
        var tokenizer = Tokenizer.FromFile(path);
        if (tokenizer.GetVocabularySize(true) > vocabulary ||
            (json["added_tokens"] is JsonArray added && added.Any(t => (uint)(int)t!["id"]! >= vocabulary)) ||
            (json["model"]?["vocab"] is JsonObject vocab && vocab.Any(kv => (uint)(int)kv.Value! >= vocabulary)))
        {
            throw new InvalidDataException("Tokenizer is larger than the embedding table.");
        }

        return DenseBundle.Digest(path);
    }
}
