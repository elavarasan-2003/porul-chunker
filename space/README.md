---
title: PorulChunker Live Demo
emoji: ⚡
colorFrom: slate
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
models:
  - elavarasant/porul-chunker-v0.1
---

# PorulChunker Live Demo

100% client-side interactive comparison of **PorulChunker** (`v0.1.0`) running our **32.3 MB INT8 ONNX** boundary detection model directly in your browser via **WebAssembly (`onnxruntime-web`)**, contrasted against naive fixed-size token chunking.

- **ONNX Model**: [`elavarasant/porul-chunker-v0.1`](https://huggingface.co/elavarasant/porul-chunker-v0.1)
- **Python (PyPI)**: [`porul-chunker`](https://pypi.org/project/porul-chunker/) (`pip install "porul-chunker[onnx]"`)
- **.NET 8 (NuGet)**: [`PorulChunker`](https://www.nuget.org/packages/PorulChunker/0.1.0) (`dotnet add package PorulChunker`)
- **Source Code**: [`elavarasan-2003/porul-chunker`](https://github.com/elavarasan-2003/porul-chunker)
