# Starlings 0.7.0-preview.2

[Convert your own local checkpoint to HT4](https://github.com/starlinghq/starling/blob/ai-v0.7.0-preview.2/ai-dotnet/tools/Starlings.Ht4/README.md), reproduce the conversion byte for byte and run the resulting bundle on Linux x64 in a .NET 10 application. The converter ships as a source tool in this tag. The four NuGets below release together. The existing Qwen4 API remains separate. Other Starling packages keep their versions.

| Package | Scope |
| --- | --- |
| `Starlings.Weights` | Read HGN1 v2 and verify dense manifests, dimensions, tensor layouts and SHA-256 digests. |
| `Starlings.Quantization` | Encode full dense matrices with signed scales, H128 rotations and circular pk16 streams. |
| `Starlings.Runtime.Rocm` | Run converted dense decoders on Strix Halo with ROCm 7 and HIPRTC. |
| `Starlings.Runtime.Cuda` | Run the same token-level API on NVIDIA with NVRTC 13. |

Experimental dense profiles cover standard Qwen2 including Qwen2.5, Qwen3 and Llama full-attention causal decoders. Smoke checkpoints are Qwen2.5-0.5B-Instruct, Qwen3-0.6B and SmolLM2-135M-Instruct. The converter accepts local FP32, BF16 and FP16 safetensors, including indexed shards. It leaves embeddings and output heads in FP16. Quantization is lossy. Evaluate application quality against the original before deploying.

Choose a [CUDA](https://github.com/starlinghq/starling/blob/ai-v0.7.0-preview.2/ai-dotnet/src/Starlings.Runtime.Cuda/README.md) or [ROCm](https://github.com/starlinghq/starling/blob/ai-v0.7.0-preview.2/ai-dotnet/src/Starlings.Runtime.Rocm/README.md) session. The caller owns tokenization, chat formatting and one sequence on a dedicated thread. Drivers and model assets are separate. The dense profile does not support vision, MoE, LoRA, speculative decoding or custom architecture code. Real-device checks cover a GeForce RTX 4060 Ti and a Radeon 8060S. Other devices and scaled RoPE are untested for dense models.
