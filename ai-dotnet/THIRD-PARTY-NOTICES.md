# Third-party notices (ai-dotnet)

The ai-dotnet packages are licensed under the MIT License or the Apache License, Version 2.0, at your option. This file lists third-party material that they incorporate (ported source, see [`PROVENANCE.md`](PROVENANCE.md)) or bring in as package dependencies with notices that users should know about. Model weights and graphs are covered by their own notices (for EmbeddingGemma 2: `model-pipeline/reference/embeddinggemma2/NOTICE-embeddinggemma2-onnx.txt` and `NOTICE-embeddinggemma2-vision-onnx.txt`).

## PyTorch (ported algorithm)

`Starlings.Models.EmbeddingGemma2` (`TorchAntialiasResampler.cs`) reproduces PyTorch's uint8 antialiased bicubic resize (PyTorch v2.14.1, commit `5c4886908584029761b579af026dcfb627c84070`). PyTorch is licensed under the BSD 3-Clause license:

```
From PyTorch:

Copyright (c) 2016-     Facebook, Inc            (Adam Paszke)
Copyright (c) 2014-     Facebook, Inc            (Soumith Chintala)
Copyright (c) 2011-2014 Idiap Research Institute (Ronan Collobert)
Copyright (c) 2012-2014 Deepmind Technologies    (Koray Kavukcuoglu)
Copyright (c) 2011-2012 NEC Laboratories America (Koray Kavukcuoglu)
Copyright (c) 2011-2013 NYU                      (Clement Farabet)
Copyright (c) 2006-2010 NEC Laboratories America (Ronan Collobert, Leon Bottou, Iain Melvin, Jason Weston)
Copyright (c) 2006      Idiap Research Institute (Samy Bengio)
Copyright (c) 2001-2004 Idiap Research Institute (Ronan Collobert, Samy Bengio, Johnny Mariethoz)

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

3. Neither the names of Facebook, Deepmind Technologies, NYU, NEC Laboratories America
   and IDIAP Research Institute nor the names of its contributors may be
   used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

The full PyTorch notice (including the Caffe2 contributors) is the `LICENSE` file at that commit.

## Kev (reimplemented source)

`Starlings.Models.Kev` (`KevText.cs`, `KevRequest.cs`, `KevEncoder.cs`, `KevResults.cs`) and `Starlings.Models.Kev.Onnx` (`KevPointerHead.cs`) reimplement in C# the request rendering, delimiter escaping, row-form encoding, pointer head and System One answer mapping of Kev (https://github.com/jaredpalmer/kev, `kev/api.py` and `kev/model.py` at commit `6b719c3c3f367295f6ef336f4f751cf5ff970abc`, tag `kev-1.0`), by Jared Palmer, licensed under the Apache License, Version 2.0. No upstream file is copied. The Kev adapter and pointer head weights (`jaredpalmer/kev-0.8b`, `jaredpalmer/kev-4b`) are Apache-2.0 per their model cards; the `Qwen/Qwen3.5-0.8B-Base` and `Qwen/Qwen3.5-4B-Base` weights and tokenizer, Copyright 2026 Alibaba Cloud, are Apache-2.0. Neither is redistributed by the package. The Apache License 2.0 text is at https://www.apache.org/licenses/LICENSE-2.0.

## Phi-4-mini chat template (ported source)

`Starlings.Models.Phi4` (`Phi4ChatTemplate.cs`; experimental, source only) is a C# port of the text sections of the `chat_template` string of `tokenizer_config.json` of `microsoft/Phi-4-mini-instruct` at commit `cfbefacb99257ffa30c83adab238a50856ac3083`, licensed under the MIT License (https://huggingface.co/microsoft/Phi-4-mini-instruct/blob/cfbefacb99257ffa30c83adab238a50856ac3083/LICENSE). Copyright (c) Microsoft Corporation. The checkpoint's `NOTICE.md` names one third-party component, flash-attention (BSD 3-Clause), which its modeling code uses; this repository neither runs nor redistributes that code. The weights and tokenizer files are not redistributed.

## Clover chat template (ported source)

`Starlings.Models.Clover` (`CloverChatTemplate.cs`; experimental, source only) is a C# port of the text sections of the `chat_template.jinja` of `Diffuspace/Clover-35B-A3B-Preview` at commit `4b0402b65e523d0183a14c431955438714cb16ff`, licensed under the Apache License 2.0 (https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview/blob/4b0402b65e523d0183a14c431955438714cb16ff/LICENSE). The template is DiffuSpace's modification of the Qwen3.6-35B-A3B template, Copyright 2026 Alibaba Cloud. The file carries a modification notice. The Clover weights and tokenizer are not redistributed by the package.

## LFM3 chat template (ported source)

`Starlings.Models.Lfm3` (`Lfm3ChatTemplate.cs`; experimental) is a C# port of the text sections of the `chat_template.jinja` of `LiquidAI/LFM3-1.7B` at commit `40ebe0aa6662c9d40389c2f5d565b6a2c6aebacd`, by Liquid AI, Inc., licensed under the LFM Open License v1.0 (https://huggingface.co/LiquidAI/LFM3-1.7B/blob/40ebe0aa6662c9d40389c2f5d565b6a2c6aebacd/LICENSE). The license conditions commercial use on the user's legal entity staying below 10 million USD annual revenue (section 5). The file carries a modification notice. The package ships the full license text as its license file (`LICENSE.txt`, acceptance required on install) and its own `THIRD-PARTY-NOTICES.md`. The LFM3 weights and tokenizer are not redistributed by the package.

## Qwen3.5-0.8B chat template and transformers (ported source)

`Starlings.Models.Qwen35` (`Qwen35ChatTemplate.cs`) is a C# port of the `chat_template.jinja` of `Qwen/Qwen3.5-0.8B` at commit `2fc06364715b967f1860aea9cf38778875588b17`, Copyright 2026 Alibaba Cloud, licensed under the Apache License, Version 2.0. The tool-calling instructions are reproduced verbatim. `Qwen35ToolCallParser.cs` ports the tool-call argument casting of transformers (`src/transformers/utils/chat_parsing/response_parser.py`, `_coerce` and `_schema_types`, commit `a906d3c4b65095f2308b6a6a193e934d03b8eb5d`, tag v5.18.0), Copyright 2026 The HuggingFace Team, licensed under the Apache License, Version 2.0. Both files carry a modification notice. The Apache License 2.0 text is at https://www.apache.org/licenses/LICENSE-2.0.

## Qwen3 and Qwen2.5 chat templates (adapted source)

`Starlings.Models.QwenChat` (`QwenChatTemplate.cs`; experimental) adapts to C# the `chat_template` strings of `tokenizer_config.json` in `Qwen/Qwen3-0.6B` at commit `c1899de289a04d12100db370d81485cdf75e47ca` and `Qwen/Qwen2.5-0.5B-Instruct` at commit `7ae557604adf67be50417f59c2c2f167def9a775`, Copyright 2024 Alibaba Cloud, licensed under the Apache License, Version 2.0. Rendering is restricted to text system, user and assistant messages, with Qwen3 thinking disabled. The package carries the attribution and modification notice in its own `THIRD-PARTY-NOTICES.md` and the full license in `LICENSE.Qwen.txt`.

## GLiNER2 (restated behaviour)

`Starlings.Models.Gliner2` (`Gliner2Text.cs`, `Gliner2Preprocessor.cs`, `Gliner2Decoder.cs`) restates the text normalization, word splitter, schema input building and span decoding of GLiNER2 2.0.0 (https://github.com/fastino-ai/GLiNER2, commit `55656fbfa01d3d4a77485e1a1eeeaf682990ccdf`), licensed under the Apache License, Version 2.0. No upstream file is copied. The `fastino/gliner2-base-v1` weights are Apache-2.0 per the model card and are not redistributed by the package; the converted graph's notice is `model-pipeline/reference/gliner2/NOTICE-gliner2-onnx.txt`. The Apache License 2.0 text is at https://www.apache.org/licenses/LICENSE-2.0.

## transformers and Pillow (restated arithmetic)

`EmbeddingGemma2ImageProcessor.GetTargetSize` and the patch order restate `get_aspect_ratio_preserving_size` and `convert_image_to_patches` of transformers (Apache-2.0, commit `c4c4605f961877852b89b97478536bb3a26b6fd1`, tag v5.19.0). `EmbeddingGemma2ImageDecoder.ApplyOrientation` follows the orientation table of Pillow's `ImageOps.exif_transpose` (MIT-CMU, commit `bb1d8e8ab8d29048624d96e3ee53cecf7c13d13d`, tag 12.3.0). No source text was copied.

## OpenCV, Clipper, PaddleOCR and NumPy (ported algorithms of Starlings.Models.PaddleOcr)

`Starlings.Models.PaddleOcr` restates, in C#, the image and geometry operations PaddleOCR's text pipeline calls, so its tensors and boxes equal the Python reference ([`PROVENANCE.md`](PROVENANCE.md) lists each file):

- OpenCV 4.10.0 (`cv::resize` INTER_LINEAR on 8-bit images, `cv::getPerspectiveTransform`, `cv::warpPerspective` INTER_CUBIC with BORDER_REPLICATE, `cv::findContours` RETR_LIST / CHAIN_APPROX_SIMPLE, `cv::convexHull`, `cv::minAreaRect`, `cv::boxPoints`, `cv::contourArea`, `cv::arcLength`, `cv::fillPoly` LINE_8 with `cv::clipLine`) at commit `71d3237a093b60a27601c20e9ee6c3e52154e8b1` (tag 4.10.0), files under `src/Starlings.Models.PaddleOcr/Geometry/`. Copyright (C) 2000-2024 the OpenCV contributors (Intel Corporation, Willow Garage, Itseez, OpenCV Foundation, Xperience AI and others). Licensed under the Apache License, Version 2.0; the C# files are modified works (ports) and say so in their headers.
- Clipper 6.4.2 (`ClipperOffset` with round joins on a closed polygon, as vendored by pyclipper at commit `f998920369565dca56d346bb30c5741e273f0b9b`, tag v1.4.0), `src/Starlings.Models.PaddleOcr/Geometry/ClipperOffset.cs`. Copyright (c) Angus Johnson 2010-2017. Licensed under the Boost Software License 1.0, whose full text the C# file carries and which follows here:

```
Boost Software License - Version 1.0 - August 17th, 2003

Permission is hereby granted, free of charge, to any person or organization
obtaining a copy of the software and accompanying documentation covered by
this license (the "Software") to use, reproduce, display, distribute,
execute, and transmit the Software, and to prepare derivative works of the
Software, and to permit third-parties to whom the Software is furnished to
do so, all subject to the following:

The copyright notices in the Software and this entire statement, including
the above license grant, this restriction and the following disclaimer,
must be included in all copies of the Software, in whole or in part, and
all derivative works of the Software, unless such copies or derivative
works are solely in the form of machine-executable object code generated by
a source language processor.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE, TITLE AND NON-INFRINGEMENT. IN NO EVENT
SHALL THE COPYRIGHT HOLDERS OR ANYONE DISTRIBUTING THE SOFTWARE BE LIABLE
FOR ANY DAMAGES OR OTHER LIABILITY, WHETHER IN CONTRACT, TORT OR OTHERWISE,
ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```

- PaddleOCR / PaddleX 3.7.2 (commit `ffb64904d23708863ff5b8da312a5cbd52a7f462`, tag v3.7.2; `DetResizeForTest`, `NormalizeImage`, `DBPostProcess`, `SortQuadBoxes`, `CropByPolys`, `OCRReisizeNormImg`, `CTCLabelDecode`), restated behaviour in `src/Starlings.Models.PaddleOcr/PaddleOcrProcessing.cs`. Copyright (c) 2024 PaddlePaddle Authors. Licensed under the Apache License, Version 2.0.
- NumPy 2.3.5 (commit `c3d60fc8393f3ca3306b8ce8b6453d43737e3d90`, tag v2.3.5; `pairwise_sum` of `np.mean` on float32, for the line confidence), restated behaviour. Copyright (c) 2005-2025, NumPy Developers. Licensed under the BSD 3-Clause license.

The PP-OCRv5 graphs and their `inference.yml` files are not redistributed: the package pins them and downloads them from PaddlePaddle's Hugging Face repositories (Apache-2.0).

## SkiaSharp (package dependency of Starlings.Models.EmbeddingGemma2.Imaging.SkiaSharp)

The decoding adapter depends on `SkiaSharp` 4.153.1 and `SkiaSharp.NativeAssets.Linux.NoDependencies` 4.153.1 (MIT, Copyright (c) 2015-2016 Xamarin, Inc., Copyright (c) 2017-2018 Microsoft Corporation). On Windows and macOS, `SkiaSharp` brings `SkiaSharp.NativeAssets.Win32` and `SkiaSharp.NativeAssets.macOS`. The native library `libSkiaSharp` incorporates third-party code listed in the `THIRD-PARTY-NOTICES.txt` file that ships inside each natives package (SHA-256 `21504c46c4c58aa64c1055bd2dcbc5f9a136b4b8c412ed3cc6740e22c5b127f5` for the Linux package): Skia, ANGLE, HarfBuzz, etc1, libpng, expat, FreeType, ICU, imgui, jsoncpp, libjpeg-turbo, libwebp, libmicrohttpd, piex, SDL, sfntly, SPIR-V Headers and Tools, zlib, and two entries that deserve attention:

- **GIF decoder (mozilla.org code, Netscape Communications Corporation).** Tri-licensed MPL 1.1 / GPL 2.0 or later / LGPL 2.1 or later; a recipient may use it under any one of the three. StarlingHq uses it under the MPL 1.1, which is a file-level copyleft on the unmodified upstream files inside the native library. StarlingHq does not modify or redistribute that source; the binary comes from Microsoft's natives package unchanged. The license block, verbatim from the notices file:

  ```
  Version: MPL 1.1/GPL 2.0/LGPL 2.1

  The contents of this file are subject to the Mozilla Public License Version
  1.1 (the "License"); you may not use this file except in compliance with
  the License. You may obtain a copy of the License at
  http://www.mozilla.org/MPL/

  Software distributed under the License is distributed on an "AS IS" basis,
  WITHOUT WARRANTY OF ANY KIND, either express or implied. See the License
  for the specific language governing rights and limitations under the
  License.

  The Original Code is mozilla.org code.

  The Initial Developer of the Original Code is
  Netscape Communications Corporation.
  Portions created by the Initial Developer are Copyright (C) 1998
  the Initial Developer. All Rights Reserved.

  Contributor(s):
    Chris Saari <saari@netscape.com>
    Apple Computer

  Alternatively, the contents of this file may be used under the terms of
  either the GNU General Public License Version 2 or later (the "GPL"), or
  the GNU Lesser General Public License Version 2.1 or later (the "LGPL"),
  in which case the provisions of the GPL or the LGPL are applicable instead
  of those above. [...] If you do not delete the provisions above, a recipient
  may use your version of this file under the terms of any one of the MPL, the
  GPL or the LGPL.
  ```

- **Adobe DNG SDK.** "This product includes DNG technology under license by Adobe Systems Incorporated." The DNG SDK License Agreement grants a non-exclusive, worldwide, royalty-free license to use, reproduce, prepare derivative works from, distribute and sublicense the software, provided copyright and other notices are kept and included in distributed copies. The adapter rejects DNG input (only PNG, JPEG, GIF, BMP and WebP are accepted), but the code is part of the native library.

Applications that ship the adapter ship the natives package and should carry its `THIRD-PARTY-NOTICES.txt`.

## torchcodec and transformers (restated video behaviour)

`EmbeddingGemma2VideoSampling` (in `Starlings.Models.EmbeddingGemma2`) restates `EmbeddingGemma2VideoProcessor.sample_frames` of transformers (Apache-2.0, commit `c4c4605f961877852b89b97478536bb3a26b6fd1`, tag v5.19.0) and NumPy's `linspace(..., dtype=int)` arithmetic. `EmbeddingGemma2VideoDecoder` (in `Starlings.Models.EmbeddingGemma2.Video.FFmpeg` and, from the same shared source, `Starlings.Models.EmbeddingGemma2.Video.FFmpeg9`) makes the FFmpeg calls that torchcodec makes on CPU (packet-scan metadata, `get_frames_at`'s seeks and seek-avoidance rule, display-matrix rotation, swscale or filter-graph RGB24 conversion) as read in torchcodec v0.17.0, commit `d9dc54238e173000bc3969eb3959777026ff9ae8` (BSD 3-Clause License, Copyright 2024 Meta). No source text was copied; `PROVENANCE.md` lists what was restated.

## FFmpeg headers (the interface of the user-supplied FFmpeg)

Each video adapter calls FFmpeg through its own bindings, `FFmpegNative.g.cs`, generated by `tools/generate-ffmpeg-bindings.py` from the headers of one FFmpeg release: `Starlings.Models.EmbeddingGemma2.Video.FFmpeg` from FFmpeg n8.1.3-17-gc389840894 (commit `c3898408946f6cbfe8e244372c250366d5639d00`, `--major 8`), `Starlings.Models.EmbeddingGemma2.Video.FFmpeg9` from FFmpeg n9.0.1 (commit `bf1b838f2ab88b4f8fd83443325c782ea0e0f7fa`, `--major 9`; headers installed from the source tree at that commit by `model-pipeline/reference/embeddinggemma2/fetch_eg2_ffmpeg9_headers.sh`). On 2026-10-14 I regenerated the FFmpeg 9 bindings from headers installed out of a shallow fetch of exactly that commit (from `https://git.ffmpeg.org/ffmpeg.git`, using the script's `configure` and `make install-headers` flags). The output is byte-identical to the committed `FFmpegNative.g.cs` (SHA-256 `e31fd244df3e45997ff790f830cf0b8d67a1408f211531fe461b387ed899b424`), and `--check` passes. The bindings #41 generated from a distribution's 9.0.1 headers are therefore those of the pinned source. Each generated file contains no FFmpeg source code, only the interface facts needed to call the libraries: function names and parameter types, the sizes of the structs used and the offsets of the fields the adapter reads or writes, and constant values. The C compiler supplies the sizes, offsets and values (`sizeof`, `offsetof`) and checks the declarations against the headers.

FFmpeg's headers are part of FFmpeg (LGPL 2.1 or later). Section 5 of the LGPL 2.1 provides that a work using only numerical parameters, data structure layouts and accessors, and small macros and inline functions from a library's header files may be used without restriction. The adapters' code, the generated bindings included, is licensed MIT OR Apache-2.0. They depend on no third-party FFmpeg bindings package.

## FFmpeg (user-supplied, not distributed)

The video adapters load FFmpeg shared libraries (`libavcodec`, `libavformat`, `libavutil`, `libswscale`, `libavfilter`; FFmpeg 8.x for `Starlings.Models.EmbeddingGemma2.Video.FFmpeg`, FFmpeg 9.x for `Starlings.Models.EmbeddingGemma2.Video.FFmpeg9`) that **the user installs**; no Starlings package contains or downloads an FFmpeg binary. FFmpeg is licensed under the LGPL 2.1 or later by default (LGPL 3.0 with `--enable-version3`); builds configured with `--enable-gpl` are GPL as a whole, and `--enable-nonfree` builds are not redistributable. Each adapter expects an LGPL build and rejects GPL and nonfree builds unless `EmbeddingGemma2FFmpegOptions.AllowNonLgplBuild` is set. Whoever distributes FFmpeg binaries with an application carries FFmpeg's license obligations (for the LGPL: dynamic linking, the license text, the corresponding source or an offer for it, unmodified library names, the user's ability to replace the libraries).

Codec patents, for information and not legal advice: H.264/AVC and H.265/HEVC are covered by patent licensing pools (Via LA for AVC and HEVC; Access Advance for HEVC); VP9 and AV1 are offered royalty-free by their developers (the AOMedia patent license for AV1), although third parties assert claims. FFmpeg's decoders come with no patent license. Because the adapters ship no codec binaries and decodes with the user's FFmpeg, codec licensing is the deployer's responsibility; seek legal advice for a distribution decision.

## onnxruntime-web (redistributed binaries of Starlings.Runtime.OnnxWeb and Starlings.Runtime.OnnxWeb.WebGpu)

`Starlings.Runtime.OnnxWeb` ships, unmodified, three files of the npm package `onnxruntime-web` 1.30.0 (`https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.30.0.tgz`, integrity `sha512-q0y+JrrtukXSzsBWEMccVfqX25LRmosXHF+CaRJmg8pZClzcV7svNc4rKY3jL02Vb7QmRMDs1SigqR4CXAfKYQ==`, built from microsoft/onnxruntime commit `f2c39fe2f838cf35ce7da92824f5a5e3ee6e88a7`, tag v1.30.0) as static web assets: `dist/ort.wasm.min.mjs`, `dist/ort-wasm-simd-threaded.mjs` and `dist/ort-wasm-simd-threaded.wasm`. `Starlings.Runtime.OnnxWeb.WebGpu` ships `dist/ort.webgpu.min.mjs`, `dist/ort-wasm-simd-threaded.asyncify.mjs` and `dist/ort-wasm-simd-threaded.asyncify.wasm` from the same package. The pin is `ai-dotnet/src/Shared/OnnxWeb/package-lock.json`; the build copies the files from `npm ci` output, and nothing from `node_modules` is in Git. ONNX Runtime is licensed under the MIT License:

```
MIT License

Copyright (c) Microsoft Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The WebAssembly binaries also contain third-party components compiled into ONNX Runtime; their notices are ONNX Runtime's `ThirdPartyNotices.txt` at the same commit. The npm package carries neither file, so both packages ship them: `LICENSE-onnxruntime.txt` (SHA-256 `2f07c727…922c`) and `ThirdPartyNotices-onnxruntime.txt` (SHA-256 `143764b9…3de3`), taken unmodified from `microsoft/onnxruntime` at `f2c39fe2f838cf35ce7da92824f5a5e3ee6e88a7` and committed in `ai-dotnet/src/Shared/OnnxWeb/`. They are at the root of each package and are served next to the binaries (`_content/<package>/ort/`), so an app that deploys the binaries deploys the notices.

## Excluded

`SixLabors.ImageSharp` is not referenced by any ai-dotnet project (Six Labors Split License, not OSI-approved; Release builds need a license key; less accurate than SkiaSharp against PIL). CI fails if it appears in any project's dependency graph.

`Sdcb.FFmpeg` (LGPL-3.0 bindings) and any package that bundles FFmpeg binaries (for example the `Sdcb.FFmpeg.runtime.*` packages) are not referenced by any ai-dotnet project; CI fails if a package whose name contains `Sdcb.FFmpeg`, or an FFmpeg native or runtime package, appears in any project's dependency graph, and if any packed Starlings package contains an FFmpeg library file.

## Qwen4 HT4

Adapted from [Roost](https://github.com/starlinghq/roost/tree/ab8500e39c939e0d58eadde607646f8dc8bf7d1c), revision `ab8500e39c939e0d58eadde607646f8dc8bf7d1c`. The inputs are the HGN reader, HT4 layout, Qwen4 arithmetic, HIP bindings and kernels under `src/Starlings.Roost.Worker.Rocm` and `kernels/rocm`, and the decoder reference under `tests/Starlings.Roost.Worker.Rocm.Tests.Rocm`. The adaptation splits file access, portable arithmetic and device execution, and adds a CUDA backend. No weights or third-party binaries are distributed.

MIT License

Copyright (c) 2026 StarlingHq

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
