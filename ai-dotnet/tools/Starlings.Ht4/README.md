# Convert a local model to HT4

This experimental tool takes an unquantized Hugging Face text checkpoint on disk and builds an HGN1 v2 bundle. The same three files work in a .NET app and the Roost DenseHt4 host. Conversion runs on the CPU. Running the model needs a supported GPU. Conversion and generation do not use Python, fetch assets, execute model code or evaluate chat templates.

## 1. Check the source

Use a model you have permission to convert. Pin its revision and keep the original directory unchanged. Point `SOURCE` at a directory with the following files.

- `config.json` with the architecture, dimensions, RoPE parameters and end tokens. A local `generation_config.json` takes precedence for end tokens.
- `model.safetensors`, or `model.safetensors.index.json` and every named shard in the same directory. FP32, FP16 and BF16 are accepted. Merge any fine-tune into the base weights before conversion.
- `tokenizer.json` compatible with Starlings.Tokenizers 0.3.6. Test the actual tokenizer. A model family alone does not determine its vocabulary or chat format.

| Experimental family | Attention | Example tested revision |
| --- | --- | --- |
| `qwen2` including Qwen2.5 | Q/K/V biases | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) |
| `qwen3` dense | Per-head Q/K RMSNorm, explicit head width | [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) |
| `llama` | Bias-free attention, including grouped query | [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) |

These profiles require standard tensor names, full causal attention, RMSNorm, SiLU gated MLP and split-half RoPE. Default RoPE is tested. Llama 3 frequency scaling is experimental and untested on a real scaled checkpoint. Tied and separate output heads are accepted. Unsupported inputs include MoE, sliding windows, multimodal or recurrent layers, other RoPE variants, GGUF, pickle and already quantized weights. Qwen4 uses its [separate prebuilt profile](../../src/Starlings.Runtime.Rocm/README.md#qwen4-text-bundle). Renaming an architecture cannot add its operators.

The largest source tensor must fit a managed byte array (just under 2 GiB). The converter processes one tensor at a time, including temporary float arrays. Allow several times the size of the largest tensor in host RAM. The GPU needs the bundle's weight bytes, runtime scratch space and a float32 KV cache of `8 × layers × KV heads × head size × capacity` bytes. Capacity defaults to the smaller of 4,096 and the model context. The maximum is 65,536 within the model's limit. Long prompts consume more time and memory.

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
| `model.hgn` | Seven HT4 projections per layer with signed FP16 scale vectors. Embeddings, any untied LM head, normalization weights and biases remain FP16. |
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

For an app install [Starlings.Runtime.Cuda](../../src/Starlings.Runtime.Cuda/README.md) or [Starlings.Runtime.Rocm](../../src/Starlings.Runtime.Rocm/README.md) at `0.7.0-preview.2`. Both bring the matching portable libraries. Use the same bundle directory in [Roost](https://github.com/starlinghq/roost/tree/main/samples/DenseHt4) to serve it on loopback. Keep the two workflows independent of the original source folder.

## 4. Measure fidelity

Run the weight-free suite on any build host. It synthesizes sharded checkpoints, checks deterministic conversion across families and dtypes, decodes a padded projection and fails on damaged or unsupported inputs.

```bash
dotnet test --project ai-dotnet/tests/Starlings.Quantization.Tests -c Release
```

For real weights, [compare.py](../../../tools/ht4/compare.py) is an optional offline check. It requires a local FP32 Transformers reference in CPU RAM. Use an isolated Python 3.12 environment. The example uses the pinned [smoke prompts](../../../tools/ht4/prompts.json). Replace them with a JSON array of raw strings that represent your workload. Include longer contexts, code and exact formats.

```bash
python3.12 -m venv /tmp/ht4-reference
py=/tmp/ht4-reference/bin/python
"$py" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
"$py" -m pip install transformers==4.53.3 tokenizers==0.21.4 numpy==2.6.0
"$py" tools/ht4/compare.py "$SOURCE" "$BUNDLE" cuda tools/ht4/prompts.json
```

The check compares tokenizer IDs, measures next-token agreement and mean KL divergence against the source, then independently decodes the HGN matrices in PyTorch and checks every final logit against the GPU. It fails on tokenization differences, decoded top-token disagreement or decoded logit error over 0.005. Add `--min-agreement 0.9` to require, for example, 90% top-token agreement with the original. Choose a threshold for your application. These are engineering checks. Assess actual generated answers before deploying a quantized model.

For other harnesses, `encode BUNDLE prompts.json` returns JSON token arrays and `logits cuda BUNDLE ids.json new.f32` writes one row of little-endian float32 next-token logits per prompt in vocabulary order. Replace `cuda` with `rocm` as appropriate.
