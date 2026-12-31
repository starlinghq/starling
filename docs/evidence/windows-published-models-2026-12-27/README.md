# Published packages on Windows Server 2025 x64, 2026-12-27

Smoke report for #78, produced by `tools/windows-model-report.ps1` at commit `6a67ee2a5dcd1187aed218181891c521eb162ae8`. The [workflow run](https://github.com/starlinghq/starling/actions/runs/52147363106/job/161250039385) used a fresh GitHub-hosted Windows runner and the published **0.5.0** packages from nuget.org. No package was built from Starling's repository source. The [full artifact](https://github.com/starlinghq/starling/actions/runs/52147363106/artifacts/17990884966) also contains restore, build and download logs.

## Environment and scope

- Microsoft Windows Server 2025 Datacenter, build 10.0.26100, x64.
- Intel Xeon 6973P-C, two cores/four logical processors reported to the hosted VM.
- .NET SDK 10.0.100; complete runtime/environment output in [dotnet-info.txt](dotnet-info.txt).
- Starlings model packages 0.5.0, Starlings.Tokenizers 0.3.4, ONNX Runtime 1.30.0 and ONNX Runtime GenAI 0.17.1. The four `packages-*.lock.json` files record the full restore graphs.

The README quickstart code and the E5Search, Gliner2Ner and QwenChat sample sources were copied into fresh projects outside the checkout. Restore used only nuget.org and a new package cache. The script checked the resolved Starlings versions and rejected project references. Model acquisition used the packages' pinned locks, anonymously, into a new model cache. Temporary package/model caches were removed after the report.

Inference ran with HTTP, HTTPS and ALL proxy variables pointing at a closed port, with NO_PROXY cleared. This is an offline smoke check, **not network-namespace isolation**. This report does not run protected release gates and changes no compatibility, maturity or qualification status.

## Results

All 17 recorded commands exited zero; `report.json` has `passed: true` and no failures.

| Program | Result | Full output |
| --- | --- | --- |
| README quickstart | All three scores equal the README to three decimals: 0.680, 0.807, 0.688. | [online](quickstart-online.txt), [offline](quickstart-offline.txt), [copied source](quickstart.cs) |
| E5Search | CPU provider; expected top passages; Microsoft.Extensions.AI and typed embeddings had maximum absolute difference zero. | [e5-search.txt](e5-search.txt) |
| Gliner2Ner | CPU provider; both built-in examples produced entities; a 618-token input was rejected at the 512-token limit. | [gliner2-ner.txt](gliner2-ner.txt) |
| QwenChat | CPU fp32x; completed with “The capital of France is Paris.” and stop finish reason. | [qwen-chat.txt](qwen-chat.txt) |

The [structured report](report.json) records the source commit, Windows/CPU details, exact commands, package version, offline-check method and score-comparison result. Timings printed by the samples are observations from this hosted VM, not performance qualification.

## Remaining for #78 and #185

#78 asks specifically for **Windows 10/11**. This run is on Windows Server, so that client-OS report remains open. DirectML was not used, and this does not supply the Windows GPU qualification requested by #185. macOS/Apple Silicon is also outside this report.
