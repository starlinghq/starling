# Starlings 0.7.0-preview.3

[Convert and run Gemma 4 12B Unified](https://github.com/starlinghq/starling/blob/ai-v0.7.0-preview.3/ai-dotnet/tools/Starlings.Ht4/README.md) inside a .NET 10 application. The same converted bundle works on both GPU runtimes. This experimental preview contains four packages.

| Package | Scope |
| --- | --- |
| `Starlings.Weights` | Validate Gemma’s alternating attention shapes and prepare decoded RGB images, timestamped frames and 16 kHz audio. |
| `Starlings.Quantization` | HT4 matrix encoding and reference decoding. The packed Google checkpoint retains its group-32 codes. |
| `Starlings.Runtime.Rocm` | Execute Unified inference on Strix Halo gfx1151 with ROCm 7 and HIPRTC. |
| `Starlings.Runtime.Cuda` | Execute the same API with CUDA 13 and NVRTC on NVIDIA GPUs. |

Use the pinned Google QAT model for the accelerated path. It supports up to four independent sequence slots for batched greedy decoding. Conversion of the BF16 model to HT4 is lossy and uses one slot. The runtime has a context ceiling of 65,536 tokens, subject to available memory. Short probes do not establish accuracy at that ceiling. Check long prompts, code and response formatting on your own workload.

The packages contain no model weights, media codecs or GPU drivers. Model access and the applicable Google model terms are separate. Existing Qwen and Llama applications can keep the original single-sequence constructor.
