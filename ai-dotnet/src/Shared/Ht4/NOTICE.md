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
