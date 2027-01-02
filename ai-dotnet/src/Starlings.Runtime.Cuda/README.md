# Starlings.Runtime.Cuda

## Gemma 4 12B Unified

[Convert the Google checkpoint and run an image prompt](https://github.com/starlinghq/starling/blob/ai-v0.7.0-preview.3/ai-dotnet/tools/Starlings.Ht4/README.md#gemma-in-an-application) with this package. The experimental group-32 profile supports text, RGB images, mono audio, timestamped video frames and up to four independent KV slots. The BF16-to-HT4 profile uses one slot. Provide your own converted bundle and decoded media.

## Dense Qwen2, Qwen3 and Llama

[Convert and verify a local checkpoint](https://github.com/starlinghq/starling/blob/ai-v0.7.0-preview.3/ai-dotnet/tools/Starlings.Ht4/README.md). Install this package at `0.7.0-preview.3` and `Starlings.Tokenizers` at `0.3.6`. The same Linux device prerequisites below apply. Required memory depends on the bundle and context. Run this code on one dedicated thread.

```csharp
using Starlings.Runtime.Cuda;
using Starlings.Tokenizers;

using var session = new DenseSession(args[0], capacity: 2048);
var tokenizer = Tokenizer.FromFile(Path.Combine(args[0], "tokenizer.json"));
int[] prompt = [.. tokenizer.Encode("The capital of France is", false).Ids];
Console.WriteLine(tokenizer.Decode(session.Generate(prompt, 16), true));
```

`Generate` resets the KV cache. Use `Reset` and `Forward` to append tokens and read next-token logits for custom decoding. The dense profile runs one sequence without adapters or drafting.

## Qwen4 text bundle

Experimental Qwen4-35B-A3B HT4 text inference in a .NET 10 app on Linux x64. Expose one device to the process. NVIDIA with a CUDA 13 compatible driver and NVRTC 13. NVRTC targets the visible GPU. Full generation needs a card in the 24 GiB class. The 16 GiB 4060 Ti ran the smaller dense models and the Qwen4 device probe. No tensor-core prefill path is claimed.

Install `Starlings.Runtime.Cuda` version `0.7.0-preview.3` and `Starlings.Tokenizers` version `0.3.6` for the text example. Weights and Quantization are exact transitive dependencies. No server, model files or native drivers are bundled.

```csharp
using Starlings.Runtime.Cuda;
using Starlings.Tokenizers;

string root = args[0];
Console.WriteLine(Qwen4Kernels.ValidateDevice()); // optional, no model files needed
var tokenizer = Tokenizer.FromFile(Path.Combine(root, "tokenizer/tokenizer.json"));
using var model = new Qwen4Session(root, useDrafter: true);
string prompt = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
    + "<|im_start|>user\nWhat is 47 * 23? Reply with the integer.<|im_end|>\n"
    + "<|im_start|>assistant\n<think></think>";
int[] ids = [.. tokenizer.Encode(prompt, false).Ids];
int[] answer = model.Generate(ids, maxTokens: 64);
Console.WriteLine(tokenizer.Decode(answer, true));
```

Use the [Qwen4 HT4 asset lock](https://github.com/starlinghq/starling/blob/412f0534ae96796229c9ac7934cbfb42f5279dd0/ai-dotnet/src/Starlings.Models.QwenChat/locks/qwen4-35b-a3b-ht4-abliterated.checkpoint.lock.json). Verify the tokenizer separately. The session checks SHA-256 for the main HGN, n-gram HGN and optional v2 drafter before device allocation. Keep all files immutable. Allow about 40 GB of disk and sufficient host RAM for the mapped table and staging buffers. Set `useDrafter: false` for serial greedy decoding.

Create, use and dispose a session on the same dedicated thread. Reuse it across requests. Each call resets the sequence, checks cancellation between chunks and returns only new IDs, excluding stop tokens. The total context budget is 16,384 tokens. Use the matching prompt template and reject reserved message delimiters inside untrusted text.

`Qwen4Kernels.Compile()` returns a native module image for advanced hosts. The raw launch ABI is experimental and tied to the exact package version. Serving features including scheduling, adapter selection, constrained decoding, prefix reuse and the HTTP API belong to [Roost](https://github.com/starlinghq/roost).
