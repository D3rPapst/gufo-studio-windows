# Third-party notices

Gufo's original source is MIT licensed; this does not relicense dependencies or
model weights. This inventory covers direct dependencies, adapted code and
acknowledged optimization references.
Transitive system/toolchain dependencies retain their upstream licenses.
`flake.lock` pins Nixpkgs revision `2fcb964de67fcf60b43471c55d5d99e61a9ccb5a`;
its package expressions record source revisions, patches and build options.
Non-Nix builds must retain the notices of the versions they actually distribute.

## Runtime and compiled code

| Component Name | Relationship | License (SPDX) | Pinned Revision / Version | Upstream Source / Location |
| --- | --- | --- | --- | --- |
| ROCm / HIP | Linked runtime | `MIT` | ROCm 7.2.3; flake.lock | [ROCm/clr](https://github.com/ROCm/clr) |
| hipBLAS | Linked | `MIT` | ROCm 7.2.3; flake.lock | [ROCm/hipBLAS](https://github.com/ROCm/hipBLAS) |
| hipBLASLt | Linked | `MIT` | ROCm 7.2.3; flake.lock | [ROCm/hipBLASLt](https://github.com/ROCm/hipBLASLt) |
| rocBLAS | Linked | `MIT` | ROCm 7.2.3; flake.lock | [ROCm/rocBLAS](https://github.com/ROCm/rocBLAS) |
| hipCUB | Headers compiled into kernels | `BSD-3-Clause` | ROCm 7.2.3; flake.lock | [ROCm/hipCUB](https://github.com/ROCm/hipCUB) |
| rocPRIM | Headers compiled into kernels | `MIT` | ROCm 7.2.3; flake.lock | [ROCm/rocm-libraries](https://github.com/ROCm/rocm-libraries) |
| rocWMMA | Headers compiled into kernels | `MIT` | ROCm 7.2.3; flake.lock | [ROCm/rocWMMA](https://github.com/ROCm/rocWMMA) |
| Composable Kernel | Adapted short-attention arithmetic; no library/header dependency | `MIT` | ROCm 7.2.3; flake.lock | [ROCm/composable_kernel](https://github.com/ROCm/composable_kernel) |
| ICU | Linked; Unicode normalization/tokenization | `Unicode-3.0` | 78.3; flake.lock | [unicode-org/icu](https://github.com/unicode-org/icu) |
| curl / libcurl | Linked; image HTTPS and evaluation client | `curl` | 8.21.0; flake.lock | [curl/curl](https://github.com/curl/curl) |
| OpenSSL | Linked; cryptographic hashes and HTTPS dependency | `Apache-2.0` | 3.6.3; flake.lock | [openssl/openssl](https://github.com/openssl/openssl) |
| libpng | Linked; Qwen-Image PNG input decoding and output encoding | `libpng-2.0` | 1.6.58; flake.lock | [pnggroup/libpng](https://github.com/pnggroup/libpng) |
| libjpeg-turbo | Linked; JPEG decoding | `IJG AND BSD-3-Clause AND Zlib` | 3.1.4.1; flake.lock | [libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo) |
| libwebp | Linked; WebP decoding | `BSD-3-Clause` | 1.6.0; flake.lock | [webmproject/libwebp](https://chromium.googlesource.com/webm/libwebp) |
| libopus | Linked; Ogg Opus audio decoding; [license text](licenses/libopus.txt) | `BSD-3-Clause` | 1.6.1; flake.lock | [xiph/opus](https://github.com/xiph/opus) |
| httparse (Rust crate) | Statically linked; HTTP request heads | `MIT OR Apache-2.0` | 1.10.1; Cargo.lock | [seanmonstar/httparse](https://github.com/seanmonstar/httparse) |
| png (Rust crate) | Statically linked; PNG decoding | `MIT OR Apache-2.0` | 0.18.1; Cargo.lock | [image-rs/image-png](https://github.com/image-rs/image-png) |
| symphonia (Rust crates) | Statically linked, unmodified; audio decoding; [license text and source](licenses/rust.txt) | `MPL-2.0` | 0.6.1; Cargo.lock | [pdeljanov/Symphonia](https://github.com/pdeljanov/Symphonia) |
| Rust standard library and crates | Statically linked into the Rust library; [license texts](licenses/rust.txt) | `MIT OR Apache-2.0` and per-crate terms | rustc in rust-toolchain.toml, with the crates its standard library bundles; crates in Cargo.lock | [rust-lang/rust](https://github.com/rust-lang/rust) |
| libsndfile | Linked; MiniMax H3 and Wan 2.2 audio input decoding (gufo-studio-windows) | `LGPL-2.1-or-later` | 1.2.2; flake.lock | [libsndfile](https://github.com/libsndfile/libsndfile) |
| libsoxr | Linked; MiniMax H3 and Wan 2.2 audio resampling (gufo-studio-windows) | `LGPL-2.1-or-later` | 0.1.3; flake.lock | [SoX Resampler](https://sourceforge.net/projects/soxr/) |
| FFmpeg | Linked libavformat/libavcodec/libavutil/libswscale for video embeddings; ffmpeg/ffprobe executables for media | `GPL-3.0-or-later` (Nix build with GPL/version3 components) | 9.0.2; flake.lock | [FFmpeg](https://github.com/FFmpeg/FFmpeg) |
| ONNX Runtime C API header | Vendored header (`third_party/onnxruntime`); the runtime DLL is loaded at run time from Windows ML, never linked or shipped; the AMD NPU execution provider comes from Windows ML and is not distributed | `MIT` | v1.23.2 (`onnxruntime_c_api.h`, `onnxruntime_ep_c_api.h`) | [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime) |
| LLVM OpenMP | Windows runtime built from upstream source; Microsoft-compatible DLL naming | `Apache-2.0 WITH LLVM-exception` | 18.1.8 (`3b5b5c1ec4a3095ab096dd780e84d7ab81f3d7ff`) | [LLVM](https://github.com/llvm/llvm-project/tree/llvmorg-18.1.8/openmp); [license](licenses/llvm-openmp.txt) |
| GNU C/C++/OpenMP runtimes | System runtime libraries; no Gufo source import | `LGPL-2.1-or-later AND (GPL-3.0-or-later WITH GCC-exception-3.1)` | glibc/GCC packages in flake.lock | [GNU](https://www.gnu.org/software/) |
| llama.cpp / ggml | Adapted quantization, attention and model-private HIP kernels | `MIT` | `5c0e9468378eba6bf3cc1989ff5d62fbbe4d9e3a`; attention `e9fa0781f1c25fc4fe8c86be1edc6970661ad6f0` | [llama.cpp](https://github.com/ggml-org/llama.cpp) |
| mikealanni/gufo | Adapted Flash-Next GDN row reuse and SSM stride optimization | `MIT` | `f450218743bcaf77e3e1f8fab78f4cd4e4aafae3` | [gufo fork](https://github.com/mikealanni/gufo/tree/f450218743bcaf77e3e1f8fab78f4cd4e4aafae3) |
| Qwen chat templates | Reference Jinja and adapted renderer behavior | `Apache-2.0` | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` (27B), `de4b8e4d43b917e7706784d8bb445c9af86a3540` (Flash-Next) | [Qwen](https://huggingface.co/Qwen/Qwen3.8-27B) |
| DS4 | Adapted loader, tokenizer, sessions and HIP kernels | `MIT` | `84cc882352757baf628a1776badf7cc54d584e28` | [antirez/ds4](https://github.com/antirez/ds4) |
| DS4 GB10/GX10 fork | Adapted paired MoE launch code, now HIP | `MIT` | `910501e` | [xangel82/DS4](https://github.com/xangel82/DS4-GB10-GX10-DSpark-CUDA) |
| h3.c | Adapted H3 geometry, scheduling and sampler; implementation reference | `MIT` | `8974cc055ea9c02fcd14cc27dfda3e1027c05153` | [antirez/h3.c](https://github.com/antirez/h3.c) |
| Spark-H3 (Spark-Attn for MiniMax-H3) | Ported algorithms of the experimental H3 block-sparse attention (`src/models/minimax_h3/sparse_plan.*`, `sparse_attention.hip`; on by default since 2.2.27): 3-D Hilbert token order, mean-Q/mean-K Top-K block routing, Reweight summaries (anchor-weighted K/V with log-mass bias); no Python/Triton code or kernels copied | `Apache-2.0` | Code-only release as read on 2026-12-10 (port manifest `sparse_commit` `ca44a1780eba8bfd9d2cbdc4a9ff813bd8c38277`) | [zechengtang/Spark-H3](https://github.com/zechengtang/Spark-H3) |
| xatlas | Vendored source in the gufo3d extension (`third_party/xatlas` of 3d-gufo-extension, linked into `gufo serve objekt`); UV unwrap for TRELLIS.2 texture baking | `MIT` | `f700c7790aaa030e794b52ba7791a05c085faf0c` | [jpcy/xatlas](https://github.com/jpcy/xatlas); [license](licenses/xatlas.txt) |
| ccv TensorOps ancestry | Attribution retained through h3.c | `BSD-3-Clause` | h3.c pin above | [liuliu/ccv](https://github.com/liuliu/ccv) |
| Real-ESRGAN | Ported `SRVGGNetCompact` network and tiling inference (`src/models/realesrgan`; `gufo serve upscale`, video upscale); checkpoints from release v0.2.5.0 are operator-supplied | `BSD-3-Clause` | License read at `a4abfb2979a7bbff3f69f58f58ae324608821e27` | [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN); [license](licenses/realesrgan.txt) |
| ACE-Step 1.5 | Ported music pipeline (`src/models/ace_step`; `gufo serve music`) | `MIT` | License read at `ca1e85fe9430179831e6bc6be790c332190a3866` | [ace-step/ACE-Step-1.5](https://github.com/ace-step/ACE-Step-1.5); [license](licenses/ace-step.txt) |
| ACE Music V1 Flash | Ported music pipeline (`src/models/ace_music`; `gufo serve music`, gufo-studio-windows); the weights are operator-supplied | Reference code `Apache-2.0`; weights `LicenseRef-ACE-Music-v1-Flash-Community-License` (TimeDomain, Inc.; requires the visible attribution "ACE Music" linked to https://acemusic.ai, see [docs/models/ace-music.md](docs/models/ace-music.md#attribution)) | License read in the release folder of the weights (`LICENSE`, 14145 bytes) | [ACE Music](https://acemusic.ai); [ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) |
| MMAudio | Ported video/text-to-audio network (`src/models/mmaudio`; `gufo serve foley`); the weights are CC BY-NC 4.0 and not shipped | `MIT` (code) | License read at `974010a026c731054592d8f777218bd9d85a6c24` | [hkchengrex/MMAudio](https://github.com/hkchengrex/MMAudio); [license](licenses/mmaudio.txt) |
| inworld voice-isolator | Ported speech-isolation network (`src/models/voice_isolator`; `gufo serve isolate`); the v1 weights (Apache-2.0) are operator-supplied | `Apache-2.0` | License and NOTICE read at `c73b3fab81a870410cbac50d2f05f25edc4d10aa` | [inworld-ai/voice-isolator](https://github.com/inworld-ai/voice-isolator); [license](licenses/inworld-voice-isolator.txt) |
| Mel-Band RoFormer | Ported music source separation network (`src/models/music_separator`; `gufo serve separate`), written from lucidrains/BS-RoFormer `MelBandRoformer`; the vocals weights (KimberleyJSN/melbandroformer, MIT model card) are operator-supplied | `MIT` | License read at `0f3717ff7b0528b6f866f16cc751985b0d926b08`; weights card at `ac9b0614ab3cd7f77219e18ba494dfd93956c348` | [lucidrains/BS-RoFormer](https://github.com/lucidrains/BS-RoFormer); [KimberleyJSN/melbandroformer](https://huggingface.co/KimberleyJSN/melbandroformer); [license](licenses/mel-band-roformer.txt) |
| Kandinsky-ImageSR-2.0 | Ported one-step image super-resolution (`src/models/kandinsky_sr`; `gufo serve upscale --device gpu`, gufo-studio-windows), written from the vendor's `kandinsky_image_sr` sources and the diffusers Kandinsky 5 transformer; the weights are operator-supplied | `MIT` (code and transformer weights) | License read at `f8119222e190be41486adda7c5153751c198ff39`; model card at `8282a763d733ca85c05ec239f0b8056b8248c0bd` | [kandinskylab/kandinsky-image-sr](https://github.com/kandinskylab/kandinsky-image-sr); [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0); [license](licenses/kandinsky-imagesr.txt) |
| FLUX.1-schnell VAE | Autoencoder inside the operator-supplied Kandinsky-ImageSR-2.0 bundle; gufo's encoder and decoder follow the diffusers `AutoencoderKL` (`Apache-2.0`) | `Apache-2.0` (as stated by the Kandinsky-ImageSR-2.0 model card) | Model card at `8282a763d733ca85c05ec239f0b8056b8248c0bd` | [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) |
| MiniMax H3 latent upscaler | Ported latent resize network (`src/models/minimax_h3/latent_upscaler.*`; `gufo serve video --h3-latent-upscaler`, gufo-studio-windows, experimental); the weights are operator-supplied | Network definition `MIT` (ComfyUI node); weights `Apache-2.0` (model card) | License read at `f34cadb19f10fee7e36091b690cac39b4eb40573`; model card at `ac1ced10fad08fc720546129b2470cbc1d9979dc` | [LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler); [LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler); [license](licenses/minimax-h3-latent-upscaler.txt) |
| Hunyuan3D-2mv | Ported multi-view shape model of the separate 3D worker build (`gufo-3d.exe`; code in the gufo3d extension, provider `hunyuan3d_mv`); not part of `gufo.exe`; the weights are operator-supplied | `LicenseRef-Tencent-Hunyuan-3D-2.0-Community-License` (does not apply in the European Union, the United Kingdom and South Korea) | License and notice read in the release folder of the weights (`LICENSE`, `NOTICE`); texts in the extension's `licenses/hunyuan3d-2.0.txt` and `hunyuan3d-2.0-notice.txt` | [tencent/Hunyuan3D-2mv](https://huggingface.co/tencent/Hunyuan3D-2mv); [Tencent/Hunyuan3D-2](https://github.com/Tencent/Hunyuan3D-2); [3d-gufo-extension](https://github.com/D3rPapst/3d-gufo-extension) |
| RIFE (Practical-RIFE IFNet 4.7) | Ported frame interpolation network (`src/models/rife`; video interpolate) | `MIT` | License read at `bbfd2ea90910789a860ea3e2b32a240cd577b75e` | [hzwer/Practical-RIFE](https://github.com/hzwer/Practical-RIFE); [license](licenses/rife.txt) |
| ComfyUI-Frame-Interpolation | Reference for the RIFE node defaults (padding, scale list, timesteps) | `MIT` | License read at `26545cc2dd95bc3d27f056016300673bdeee78f5` | [Fannovel16/ComfyUI-Frame-Interpolation](https://github.com/Fannovel16/ComfyUI-Frame-Interpolation); [license](licenses/comfyui-frame-interpolation.txt) |
| TripoSG | Ported image-to-3D pipeline of the separate `gufo serve objekt` worker build (branch feat/triposg); not part of this package's `gufo.exe` | `MIT` | License read at `fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c` | [VAST-AI-Research/TripoSG](https://github.com/VAST-AI-Research/TripoSG); [license](licenses/triposg.txt) |
| TRELLIS.2 | Ported image-to-3D pipeline of the separate `gufo serve objekt` worker build (branch feat/trellis2); not part of this package's `gufo.exe` | `MIT` | License read at `75fbf0183001ed9876c8dbb35de6b68552ee08bd` | [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2); [license](licenses/trellis2.txt) |
| DINOv3 | Image encoder used by TRELLIS.2 in that worker build (Built with DINOv3); the weights are operator-supplied | `LicenseRef-DINOv3-License` (last updated August 19, 2025) | License read at `6876159a11b4df116f30f667f8c9888617df0751`; identical to `LICENSE.md` of the Hugging Face snapshot facebook/dinov3-vitl16-pretrain-lvd1689m | [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3); [license](licenses/dinov3.txt) |

Upstream license texts are retained in `licenses/` and
[src/models/deepseek_v4_flash/LICENSE.ds4](src/models/deepseek_v4_flash/LICENSE.ds4).
CMake installs these with `LICENSE`, `NOTICE` and this inventory under
`share/licenses/gufo`. Preserve embedded copyright notices when modifying
adapted code. Model-private changes and import boundaries are recorded in the
[DS4 provenance](src/models/deepseek_v4_flash/UPSTREAM.md),
[DS4 HIP import](src/models/deepseek_v4_flash/kernels/rocm/mmq/VENDOR.md),
[Flash-Next HIP import](src/models/qwen38_flash_next/kernels/rocm/mmq/VENDOR.md)
and [H3 quality record](docs/internal/models/minimax-h3/QUALITY.md).

This software is based in part on the work of the Independent JPEG Group.

The model ports above (Real-ESRGAN, ACE-Step 1.5, MMAudio, inworld
voice-isolator, RIFE, TripoSG, TRELLIS.2, Mel-Band RoFormer, Kandinsky-ImageSR-2.0, the MiniMax H3 latent upscaler) are reimplementations in C++/HIP that follow the upstream code;
their license texts are kept verbatim in `licenses/`, copied from the
upstream `LICENSE` file at the revision named in the table. "License read at"
names the revision whose license file was copied, not necessarily the
revision the port started from. TRELLIS.2 is built with DINOv3; the DINOv3
License asks that a copy of it accompanies any redistribution of the DINO
Materials (section 1.b.i). Gufo distributes neither DINOv3 nor any other
model weights.

The mikealanni/gufo fork retains the same Copyright (c) 2026 gufo contributors
notice and MIT text as Gufo's root `LICENSE`.

Gufo loads FFmpeg libraries on demand for video embeddings and invokes
ffmpeg/ffprobe as separate processes for media tools. The pinned Nix build
enables GPL/version3 components; a system FFmpeg build can have different
terms. Redistributors bundling FFmpeg or other copyleft dependencies must also
provide their applicable license texts and corresponding source/build materials,
not just this MIT license. The pinned Nixpkgs expressions and `flake.lock`
identify those sources and build recipes; a source URL alone is not a substitute
for fulfilling the applicable distribution terms.

The official 0731 DeepSeek continuations in
`tests/models/deepseek_v4_flash/fixtures/official-0731.json` come from DS4 revision
`6289c516273979173abbc062209a81dd3706b804`; the fixture retains source hashes and
its upstream MIT notice. External model files are never part of the binary package.

## Optimization inspiration

The following projects informed Gufo's Strix Halo optimization work:

- [LaurentZuijdwijk/llama.cpp](https://github.com/LaurentZuijdwijk/llama.cpp) — [MIT license](https://github.com/LaurentZuijdwijk/llama.cpp/blob/11bfe8a633fa02bac251db6cf21bd5ddab282a64/LICENSE).
- [Nathanw1014/strix-halo-llamacpp](https://github.com/Nathanw1014/strix-halo-llamacpp) — [MIT license](https://github.com/Nathanw1014/strix-halo-llamacpp/blob/ce15ecca66e5e5a9aefa1ebc82357cb901330c86/LICENSE).
- [gaetan-puleo/llama-cpp-strix-halo](https://github.com/gaetan-puleo/llama-cpp-strix-halo) — [MIT license](https://github.com/gaetan-puleo/llama-cpp-strix-halo/blob/860c828363988d3e4b3d5c2b701dcba3d7b9f26c/LICENSE).
- [halo-box/strix-llama.cpp](https://github.com/halo-box/strix-llama.cpp) — [MIT license](https://github.com/halo-box/strix-llama.cpp/blob/5081bc747b2d433964d66c37b80f350b248fb2fe/LICENSE).

License links pin the notices reviewed for these inspiration credits.
The three llama.cpp forks share the
ggml authors' notice in [licenses/llama.cpp.txt](licenses/llama.cpp.txt);
Nathan Wilson's notice is retained in
[licenses/strix-halo-llamacpp.txt](licenses/strix-halo-llamacpp.txt).

## Build and development only

| Component Name | Relationship | License (SPDX) | Pinned Revision / Version | Upstream Source / Location |
| --- | --- | --- | --- | --- |
| LLVM/Clang | HIP build toolchain | `Apache-2.0 WITH LLVM-exception` | ROCm LLVM from flake.lock | [ROCm/llvm-project](https://github.com/ROCm/llvm-project) |
| ROCprofiler SDK / ROCTx | Development profiling and benchmark markers only | `MIT` | ROCm 7.2.3; flake.lock | [ROCm/rocprofiler-sdk](https://github.com/ROCm/rocprofiler-sdk) |
| PyTorch ROCm | Independent evaluation; not shipped | `BSD-3-Clause` | 2.12.0; flake.lock | [pytorch/pytorch](https://github.com/pytorch/pytorch) |
| Torchvision | Evaluation; not shipped | `BSD-3-Clause` | 0.27.0; flake.lock | [pytorch/vision](https://github.com/pytorch/vision) |
| LPIPS | Evaluation; not shipped | `BSD-2-Clause` | 0.1.4; flake.lock | [PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity) |
| Transformers / Accelerate / Safetensors / Hugging Face Hub | Evaluation, artifact inspection and model acquisition | `Apache-2.0` | flake.lock | [Hugging Face](https://github.com/huggingface) |
| NumPy / SciPy | Evaluation arrays and signal analysis | `BSD-3-Clause` | flake.lock | [NumPy](https://github.com/numpy/numpy), [SciPy](https://github.com/scipy/scipy) |
| Requests | Evaluation HTTP client | `Apache-2.0` | flake.lock | [Requests](https://github.com/psf/requests) |
| OpenAI Python SDK | Local API compatibility checks; not shipped | `Apache-2.0` | 2.41.1; flake.lock | [openai-python](https://github.com/openai/openai-python) |
| SoX | Development audio utility | `GPL-2.0-or-later` | flake.lock | [SoX](https://sourceforge.net/projects/sox/) |
| antirez/ds4 | Optional benchmark package; not shipped with Gufo | `MIT` | `0aaea5a238fb41a35106a551e73c8409dfb751ac` | [Nix recipe](.devops/nix/ds4-reference.nix) |
| llama.cpp reference builds | Optional benchmark packages; not shipped with Gufo | `MIT` | Release `68d9053a`; Flash-Next MTP `6fcaa16f` | [Nix recipes](.devops/nix/llama-cpp-reference.nix) |
| Torchvision AlexNet weights | Evaluation data only; not shipped | `NOASSERTION` | SHA-256 `7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02` | [PyTorch model distribution](https://download.pytorch.org/models/alexnet-owt-7be5be79.pth) |

Python/PyTorch and reference scripts are not installed with Gufo. Their own
transitive dependencies, including Triton and MIOpen, remain development-only. Kernel/tuning
executables are built only with `GUFO_BUILD_TOOLS=ON`; ROCprofiler is supplied
by the development shell. Ordinary build tools (CMake, Ninja, pkg-config,
and the host compiler) retain their own licenses and are not Gufo code.

The LPIPS evaluator checks the AlexNet digest above and calibration digest
`df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0`, records the
loaded module hash and library versions, and requires locally available weights.

## External Model Artifacts (Non-Distributed)

Model checkpoints are not part of the gufo source or binary
distribution. Operators obtain them directly from their publisher and remain
responsible for the terms governing their location and use.

### TAEW2.2-Super (TAEHV)

- **Artifact**: `taew2_2_super.pth` of [madebyollin/taehv](https://github.com/madebyollin/taehv)
  at commit `9055eee0391548d1787938d040a161cbe396bf98`; the decoder tensors,
  converted to an F32 safetensors file (`taew2_2_super.safetensors`) that the
  operator places in the Wan 2.2 `vae/` directory for `gufo.fast_decode`.
- **License**: MIT, Copyright (c) 2025 Ollin Boer Bohan. Gufo neither ships nor
  automatically downloads these weights.
- **Reference implementation**: `taehv.py` of the same repository (MIT), used
  for the native decoder (`src/models/wan22/vae.hip`, `TaeDecoder`) and its
  GPU check (`wan22_vae_video_check tae`); development-only.

### EmbeddingGemma 2

- **Artifact**: [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2) at revision `914f7f89142e33e77833254d9c9b90c3cef7303b`, with BF16 safetensors, a tokenizer, and a model configuration.  Gufo reads the text backbone only.
- **License**: Apache-2.0 as declared in the model card metadata.  Gufo neither ships nor automatically downloads these weights.
- **Reference implementation**: Transformers and sentence-transformers, both Apache-2.0.  The Python reference dependencies are development-only.

### Qwen-Image-2.1

- **Artifact**: [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1),
  revision `b3179ad355be050328e483a9dfdd9e60cd62adfa`; separate BF16
  safetensors, tokenizer and model configuration.
- **License**: [Qwen Research License Agreement, September 20, 2026](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/b3179ad355be050328e483a9dfdd9e60cd62adfa/LICENSE).
  The granted use is non-commercial; commercial use requires a separate license.
  Gufo neither ships nor automatically downloads these weights.
- **Reference implementation**: Diffusers and Transformers, Apache-2.0.
  Native inference follows the [pinned operator contract](src/models/qwen_image_21/UPSTREAM.md);
  Python reference dependencies are development-only.
- **Publisher notice**: “Qwen is licensed under the Qwen RESEARCH LICENSE
  AGREEMENT, Copyright (c) 2026 Hangzhou Tongyi Laboratory Technology Co., Ltd.
  All Rights Reserved.”

### MiniMax H3 FL2VA

- **Component Name**: MiniMax H3 Base FL2VA checkpoint
- **Upstream URL**: https://huggingface.co/MiniMaxAI/MiniMax-H3
- **Pinned Revision**: `42ed227ee7df40d41602854ae760620d6eb651fe`
- **Component Used**: Locally supplied BF16 text encoder, Omni Transformer,
  VisualVAE, AudioVAE, tokenizer, scheduler configuration, and metadata under
  `FL2VA/`
- **License**: MiniMax H3 Community License Agreement dated August 2, 2026, or
  separate operator-specific authorization where required
- **License File SHA-256 at Pinned Revision**:
  `59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44`
- **Copyright / Notice Source**: Copyright © 2026 MiniMax. All Rights Reserved.
- **Relationship**: External, access-controlled, operator-supplied runtime
  artifact. It is never committed, packaged, mirrored, automatically
  downloaded, or redistributed by gufo.
- **Operational Boundary**: Every operator must independently obtain access
  from MiniMax, accept or obtain the terms applicable to that operator, and
  configure a local checkpoint path. Possession of the gufo source
  does not grant model rights.
- **Serving Boundary**: The engine supplies numerical execution only. Anyone
  exposing H3 through an API is responsible for the publisher's user terms,
  acceptable-use, safeguards, disclosures, reporting, attribution, and
  territorial requirements.

The project records an operator attestation that the dedicated development
machine is authorized for this work. The repository does not contain private
license correspondence or credentials and does not independently make a legal
determination about a downstream operator.

### Qwen3-VL-32B Encoder Component

- **Component Name**: Qwen3-VL-32B encoder weights used by MiniMax H3
- **Upstream URL**: https://github.com/QwenLM/Qwen3-VL
- **Pinned Revision**: Supplied as part of the pinned MiniMax H3 FL2VA package
- **Component Used**: H3 prompt encoder through layer 50
- **SPDX License Identifier**: `Apache-2.0`
- **Relationship**: External model component within the operator-supplied H3
  checkpoint; not distributed by gufo

See [the MiniMax H3 guide](docs/models/minimax-h3.md) for the acquisition, release, and
runtime boundary.
