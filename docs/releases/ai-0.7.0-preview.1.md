# Starlings 0.7.0-preview.1

This experimental preview adds in-process Qwen4 HT4 text inference on Linux x64 and two portable .NET 10 libraries. The CPU packages retain their 0.6.0 versions. Choose a GPU package to install both portable dependencies at the tested version.

| Package | Scope |
| --- | --- |
| `Starlings.Weights` | Read an HGN1 v2 tensor directory, verify payloads and map large tables. |
| `Starlings.Quantization` | Decode pk16 streams, encode a normalized stream with the reference encoder, rotate and lay out HT4 weights. |
| `Starlings.Runtime.Rocm` | Run greedy text generation and optional compact speculative decoding on AMD Strix Halo with ROCm 7. |
| `Starlings.Runtime.Cuda` | Run the same token API using CUDA Driver API and NVRTC 13 on NVIDIA. |

See the [AMD example](https://github.com/starlinghq/starling/blob/ai-v0.7.0-preview.1/ai-dotnet/src/Starlings.Runtime.Rocm/README.md) or [NVIDIA example](https://github.com/starlinghq/starling/blob/ai-v0.7.0-preview.1/ai-dotnet/src/Starlings.Runtime.Cuda/README.md). Each app owns one session on one thread and explicitly supplies its [locked Qwen4-35B-A3B abliterated HT4 checkpoint](https://github.com/starlinghq/starling/blob/412f0534ae96796229c9ac7934cbfb42f5279dd0/ai-dotnet/src/Starlings.Models.QwenChat/locks/qwen4-35b-a3b-ht4-abliterated.checkpoint.lock.json). This variant can produce unrestricted content. Model assets and GPU drivers are separate. The application controls tokenization and caps the combined prompt and generation at 16,384 tokens.

## Validation and limits

The release drill builds both runtimes in isolated console apps using the packed archives. Weight-free tests cover all 65,536 pk16 states, wraparound, encoding, transforms, packing, file validation, corruption and asset rejection. The decoder probe checks exact values on the Radeon 8060S, GeForce RTX 3090 and GeForce RTX 4060 Ti.

Only the locked text profile is included. Vision, other checkpoints, full checkpoint quantization, multiple simultaneous sequences, cross-request prefix reuse and in-process adapter selection are outside this preview. The 16 GiB 4060 Ti was used only for the decoder probe. Other devices are untested. The raw kernel launch ABI may change between previews.
