# Qwen4-35B-A3B on a local server

Use this source-checkout tool to choose a bundle, verify an existing deployment or send a text prompt to an OpenAI-compatible server. All seven distributions use the same parameter class. Quantization, companion files and weight edits vary. The four Halogen presets share one checkpoint.

Starling provides asset acquisition and a client here. The server owns tokenization, chat formatting and generation. There is no in-process Qwen4 backend, Roost HIP qualification or ONNX conversion. Do not use the older QwenChat renderer for these files.

## Choosing weights

Prefix each suffix with `qwen4-35b-a3b-`. Disk totals include every file in the corresponding [lock](../../src/Starlings.Models.QwenChat/locks), before runtime preparation. Main file size is not peak memory.

| Suffix | Main file | Total disk | Intended use |
| --- | ---: | ---: | --- |
| `frost3` | 17.18 GiB | 28.96 GiB | RTX 3090, most VRAM headroom of the three |
| `frost3.5` | 18.28 GiB | 30.05 GiB | RTX 3090, initial smoke target |
| `frost4` | 20.46 GiB | 32.24 GiB | RTX 3090, start with a shorter context |
| `ht4-abliterated` | 17.13 GiB | 37.54 GiB | Existing Halogen deployment with n-gram, MTP v2 and vision files |
| `ud-q6-k-xl` | 28.36 GiB | 48.63 GiB | 128 GiB shared-memory candidate |
| `q8-0` | 35.61 GiB | 55.87 GiB | 128 GiB shared-memory candidate |
| `bf16` | 33.63 GiB | 105.06 GiB | Three shards, tight capacity experiment only |

[Tundra FROST](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-FROST-Uncensored-GGUF/tree/3ec676be6268b963138c0e74964d27db99da1f88) uses a shared 10.73 GiB n-gram table in host RAM. The optional control vector is excluded. [Halogen HT4](https://huggingface.co/blueandhack/Qwen4-35B-A3B-abliterated-hgn/tree/63854dbf783444f8f8c845c1f23aa922a5348c01) has edited weights. Treat outputs as distinct across these distributions.

The larger [Unsloth GGUF sets](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda) each exceed 24 GiB in the first shard alone. Keep every numbered shard together and load the first one with a Qwen4-capable server. For Strix Halo, test Q6 first, then Q8. Measure available unified memory after OS and driver reservations, KV cache, scratch space and other allocations. BF16 leaves under 23 GiB even before those costs on a 128 GiB machine. Fit and throughput are untested. A CUDA result cannot qualify HIP.

## Acquire and verify

Run from the repository root with its pinned SDK. Only `download` fetches weights. Review the upstream licenses and distribution terms before redistributing assets.

```sh
chat=ai-dotnet/tools/Starlings.Qwen4.Chat
store=ai-dotnet/tools/Starlings.Acquisition.Tool
id=qwen4-35b-a3b-frost3.5
dotnet run --project "$chat" -- list
dotnet run --project "$store" -- lock "$id"
dotnet run --project "$store" -- download "$id"
dotnet run --project "$store" -- verify "$id"
dotnet run --project "$store" -- path "$id"
```

For an existing deployment, run `dotnet run --project "$chat" -- verify "$id" /path/to/models/qwen4`. This checks lengths and SHA-256 digests offline and prints the entry point. Verify before preparation. Tundra rewrote its working copy of `expert-profile-40x256.bin` during the local run. Keep runtime-generated files outside the acquisition cache.

## Chat and smoke tests

Use a trusted server. For [Tundra](https://github.com/alesha-pro/Tundra), prepare a separate working copy of the verified files under `models/qwen4` in the runtime directory. With v0.3.1, run `python configs/prepare.py qwen4 --frost frost3.5 --gpus 1`, set `model_name` in the generated `qwen4.json` to `qwen4-35b-a3b-frost3.5` and start `bin/tundra serve --config qwen4.json`. Keep the server on loopback. For GGUF, configure the server alias to match the full bundle id.

```sh
export QWEN4_BASE_URL=http://127.0.0.1:8080/v1/
unset QWEN4_API_KEY
dotnet run --project "$chat" -- smoke "$id"
echo "Why is the sky blue?" | dotnet run --project "$chat" -- ask "$id"
```

For a trusted Halogen router, set the base URL ending in `/v1/` and supply `QWEN4_API_KEY` through your environment if required. Use `qwen4-fast`, `qwen4-abliterated`, `qwen4-reason` or `qwen4-deep` in place of the bundle id. The tool preserves the server's sampling and reasoning defaults. It checks the advertised models before sending a prompt and disables proxies and redirects. A route name alone cannot authenticate a checkpoint. Verify its files on the server.

The smoke command requires a completed reply of exactly `133` after trimming whitespace for 19 × 7. It tests connectivity and one generation, without establishing accuracy, maximum context or model parity.

## Local smoke results

On 2027-01-01, the .NET tool received `133` from all four Halogen aliases and from FROST3.5 on an RTX 3090. The fast route and FROST3.5 also answered `Paris` when asked for France's capital. All 12 HT4 files and all five FROST3.5 files passed SHA-256 verification.

The 3090 run used Tundra 0.3.1 with DFlash-2, a 32,768-token context and no control vector. After both requests, `nvidia-smi` reported 20,542 MiB used on the 24,576 MiB card. This is a point measurement for the whole device. FROST3, FROST4 and the three larger GGUF sets have metadata checks only.
