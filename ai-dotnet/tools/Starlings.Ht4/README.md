# Convert a local model to HT4

This experimental tool takes a supported local Hugging Face checkpoint and builds an HGN1 v2 bundle. The same three files work in a .NET app and the Roost DenseHt4 host. Conversion runs on the CPU. Running the model needs a supported GPU. Conversion and generation do not use Python, fetch assets, execute model code or evaluate chat templates.

## 1. Check the source

Use a model you have permission to convert. Pin its revision and keep the original directory unchanged. Point `SOURCE` at a directory with the following files.

- `config.json` with the architecture, dimensions, RoPE parameters and end tokens. A local `generation_config.json` takes precedence for end tokens.
- `model.safetensors`, or `model.safetensors.index.json` and every named shard in the same directory. The standard path accepts FP32, FP16 and BF16. Gemma also has the packed path below. Merge any fine-tune into the base weights before conversion.
- `tokenizer.json` compatible with Starlings.Tokenizers 0.3.6. Test the actual tokenizer. A model family alone does not determine its vocabulary or chat format.

| Experimental family | Attention | Example tested revision |
| --- | --- | --- |
| `qwen2` including Qwen2.5 | Q/K/V biases | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) |
| `qwen3` dense | Per-head Q/K RMSNorm, explicit head width | [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) |
| `llama` | Bias-free attention, including grouped query | [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) |

The three text-only profiles require standard tensor names, full causal attention, RMSNorm, SiLU gated MLP and split-half RoPE. Default RoPE is tested. Llama 3 frequency scaling is experimental and untested on a real scaled checkpoint. Tied and separate output heads are accepted. Unsupported inputs include MoE, sliding windows, multimodal or recurrent layers, other RoPE variants, GGUF, pickle and already quantized weights. Qwen4 uses its [separate prebuilt profile](../../src/Starlings.Runtime.Rocm/README.md#qwen4-text-bundle). Renaming an architecture cannot add its operators.

The largest source tensor must fit a managed byte array (just under 2 GiB). The converter processes one tensor at a time, including temporary float arrays. Allow several times the size of the largest tensor in host RAM. The GPU needs the bundle's weight bytes, runtime scratch space and a float32 KV cache of `8 × layers × KV heads × head size × capacity` bytes. Capacity defaults to the smaller of 4,096 and the model context. The maximum is 65,536 within the model's limit. Long prompts consume more time and memory.

### Gemma 4 12B Unified

Use an entire checkpoint with its matching `processor_config.json` and `chat_template.jinja` alongside the files above. Conversion validates the processor settings and records both file hashes. It never executes a template. These experimental profiles are specific to the 48-layer Unified architecture.

| Source | Converted profile | Projection storage |
| --- | --- | --- |
| [Google instruction-tuned QAT](https://huggingface.co/google/gemma-4-12B-it-qat-w4a16-ct/tree/1d2c2d7f2466070e69d6fb3fd5ce9a7d75f2f6ee) | `gemma4_unified_w4a16` | Preserve the original symmetric group-32 integer codes. Store the scales as binary16. Recommended for GPU inference. |
| [Google instruction-tuned BF16](https://huggingface.co/google/gemma-4-12B-it/tree/43c9d014b231474fa7212dbb48a762566c2b255d) | `gemma4_unified` | Fit HT4 projections on the CPU. This is a separate, lossy conversion. |

The converter detects the layout from the configuration. Both profiles include tied embeddings, local 1,024-position sliding attention, full attention every sixth layer, audio and image projections, and timestamped video frames. Supply decoded media in the app. No checkpoint, codec, Python environment or serving endpoint is required at runtime beyond the converted bundle and the device libraries.

## 2. Convert, verify and reproduce

Use the [pinned SDK](../../../global.json) at the repository root. Supply absolute paths. Use a new directory for the output and keep the temporary filesystem large enough for a second copy during reproduction.

```bash
set -euo pipefail
SOURCE=/data/my-checkpoint
BUNDLE=/data/my-checkpoint.ht4
project=ai-dotnet/tools/Starlings.Ht4
dotnet restore "$project" --locked-mode
dotnet build "$project" -c Release --no-restore
tool="$project/bin/Release/net10.0/Starlings.Ht4.dll"
dotnet "$tool" convert "$SOURCE" "$BUNDLE"
dotnet "$tool" verify "$BUNDLE"
dotnet "$tool" reproduce "$SOURCE" "$BUNDLE"
```

Conversion checks the actual tensor set, shapes, extents and index, recomputes input digests before publishing, verifies payload checksums and moves the staged directory into place. It refuses to overwrite an existing output. `reproduce` rebuilds from the original directory and compares SHA-256 for all three files. Hold the tool revision, .NET runtime, platform and inputs fixed. No wall-clock time, absolute path or scheduling-dependent random seed enters the output.

| Output | Contents |
| --- | --- |
| `model.hgn` | Weights in the selected profile, including projections, normalization parameters and embeddings. Gemma also includes media weights and FP32 residual scalars. |
| `tokenizer.json` | Local tokenizer. For SmolLM2 the leading individual-digit split is expressed as isolated Unicode number literals before byte-level tokenization. This expansion can slow text encoding. |
| `ht4.json` | Schema version, logical dimensions, end tokens, position encoding, input hashes and both asset hashes. Save its printed digest in a trusted location. |

`verify` detects damage. A self-contained directory cannot authenticate its own origin. Keep files immutable and pass the independently trusted manifest digest to `DenseSession` when distributing a model. Four bits applies to matrix payloads. Expect a smaller saving for models with large vocabularies and a small transformer.

## 3. Run

Use Linux x64 and expose one GPU. Choose `cuda` for NVIDIA with a CUDA 13 driver and NVRTC 13, or `rocm` for Strix Halo gfx1151 with ROCm 7 and HIPRTC. On a shared Roost workstation put GPU commands inside the repository's device lease.

```bash
dotnet "$tool" run cuda "$BUNDLE" 16 'The capital of France is'
dotnet "$tool" run rocm "$BUNDLE" 16 'The capital of France is'
```

Pick the command for your device. The prompt is raw text with no automatic BOS or chat formatting. Supply the checkpoint's own rendered prompt for instruction tuning. Only generated text is printed. For example, with Qwen3 and thinking disabled in Bash, use `$'<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'`.

For an app install [Starlings.Runtime.Cuda](../../src/Starlings.Runtime.Cuda/README.md) or [Starlings.Runtime.Rocm](../../src/Starlings.Runtime.Rocm/README.md) at `0.7.0-preview.3`. Both bring the matching portable libraries. Use the same bundle directory in [Roost](https://github.com/starlinghq/roost/tree/main/samples/DenseHt4) to serve it on loopback. Keep the two workflows independent of the original source folder.

### Gemma in an application

Use the namespace of the installed runtime. This example takes a bundle path and a file of 768 × 384 decoded RGB bytes in row-major order. It feeds an image between the opening and closing markers and stops at the bundle’s end tokens.

```csharp
using Starlings.Runtime.Cuda;
using Starlings.Tokenizers;
using Starlings.Weights;

using var session = new DenseSession(args[0], 4096);
var tokenizer = Tokenizer.FromFile(Path.Combine(args[0], "tokenizer.json"));
int[] Encode(string value) => [.. tokenizer.Encode(value, false).Ids];
var image = GemmaMedia.Image(File.ReadAllBytes(args[1]), 768, 384);
session.Forward(Encode("<bos><|turn>user\n<|image>"), []);
session.ForwardMedia(image, []);
var answer = new List<int>();
int next = session.ForwardGreedy(Encode("<image|>Describe this image.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"));
while (answer.Count < 128 && !session.Profile.StopIds.Contains(next))
{
    answer.Add(next);
    next = session.ForwardGreedy([next]);
}
Console.WriteLine(tokenizer.Decode(answer.ToArray(), true));
```

For audio, use `GemmaMedia.Audio` with mono float samples at 16 kHz, at most 30 seconds. For video, call `GemmaMedia.VideoFrame` for each RGB frame and its timestamp. `Render()` supplies the exact text with boundary markers and repeated placeholder tokens. Split at those placeholders and call `ForwardMedia` **once per item** in their place. Keep all patches of one image together so local attention sees the whole image. Call `Reset()` between independent conversations.

To process one complete media message together, call `session.ForwardMedia(prefix, image, suffix, logits)`. Pass the opening marker at the end of `prefix` and the closing marker at the start of `suffix`. Omit the repeated placeholders. When a group-32 message fits one 512-token tile, text and media share a single pass. Text and audio remain causal. Larger messages and HT4 use separate passes.

The group-32 runtime uses binary16 matrix inputs and KV storage with float accumulation. It checks every value before using an optional compact representation for the tied embedding. If any value fails to round-trip, the whole table stays in binary16. To compare against float operations, use `new DenseSession(path, capacity, manifestSha256, fullPrecision: true)`. This disables the accelerated group-32 path and doubles the KV bytes per position. It cannot restore information already lost during training or conversion.

For up to four independent group-32 sessions sharing weights, pass `sequenceSlots: 4` with `fullPrecision: false`. Use `SelectSequence(i)`, reset and prefill each slot, then call `DecodeGreedy(slots, tokenIds, answers)` with one token for each distinct live slot. Positions may differ. For short prompts, `PrefillGreedy(slots, lengths, tokens, answers)` accepts one positive length per slot and the concatenated token spans, up to 512 tokens in total within session capacity. Each query only reads its own slot. Keep longer histories on the tiled single-sequence prefill path. All operations stay on the owning thread. The caller handles stop tokens, scheduling, and admission.

## 4. Measure fidelity

Run the weight-free suite on any build host. It synthesizes sharded checkpoints, checks deterministic conversion across families and dtypes, decodes a padded projection and fails on damaged or unsupported inputs.

```bash
dotnet test --project ai-dotnet/tests/Starlings.Quantization.Tests -c Release
```

[compare.py](../../../tools/ht4/compare.py) checks raw text offline. The three text-only profiles use a local FP32 Transformers model in CPU RAM. For Gemma group-32 it reads the original packed safetensors directly, reconstructs the projections in PyTorch and requests full-precision logits from the GPU. It does not check media or the lossy Gemma HT4 conversion. Use an isolated Python 3.12 environment. The example uses the pinned [smoke prompts](../../../tools/ht4/prompts.json). Replace them with a JSON array of raw strings that represent your workload. Include longer contexts, code and exact formats.

```bash
python3.12 -m venv /tmp/ht4-reference
py=/tmp/ht4-reference/bin/python
"$py" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
"$py" -m pip install transformers==4.53.3 tokenizers==0.21.4 numpy==2.6.0
"$py" tools/ht4/compare.py "$SOURCE" "$BUNDLE" cuda tools/ht4/prompts.json
```

The check compares tokenizer IDs, measures next-token agreement and mean KL divergence against the source, and checks every final logit against the GPU. For Qwen2, Qwen3 and Llama it also decodes the HGN matrices independently in PyTorch. It fails on tokenization differences, decoded top-token disagreement or decoded logit error over 0.005. Add `--min-agreement 0.9` to require, for example, 90% top-token agreement with the original. Choose a threshold for your application. These are engineering checks. Assess actual generated answers before deploying a quantized model.

Long, repetitive synthetic Gemma prompts have exceeded the 0.005 logit tolerance even when the predicted token agreed. The check reports those failures. Binary16 inference can also produce different tokens from the full-precision diagnostic.

For other harnesses, `encode BUNDLE prompts.json` returns JSON token arrays and `logits cuda BUNDLE ids.json new.f32` writes one row of little-endian float32 next-token logits per prompt in vocabulary order. Use `logits-f32` to select the Gemma group-32 diagnostic. Replace `cuda` with `rocm` as appropriate.
