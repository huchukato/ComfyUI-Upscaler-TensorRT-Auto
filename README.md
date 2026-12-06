<div align="center">

<img src="https://raw.githubusercontent.com/huchukato/ComfyUI-Upscaler-TensorRT-Auto/master/banner.png" alt="Auto TensorRT Upscaler Banner" width="100%" />

# ComfyUI Upscaler TensorRT ⚡

[![python](https://img.shields.io/badge/python-3.12.3-green)](https://www.python.org/downloads/release/python-3123//)
[![cuda](https://img.shields.io/badge/cuda-13.1-green)](https://developer.nvidia.com/cuda-downloads)
[![trt](https://img.shields.io/badge/TRT-10.14.1.48-green)](https://developer.nvidia.com/tensorrt)
[![by-nc-sa/4.0](https://img.shields.io/badge/license-CC--BY--NC--SA--4.0-lightgrey)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.en)

</div>

This project provides a [Tensorrt](https://github.com/NVIDIA/TensorRT) implementation for fast image upscaling using models inside ComfyUI (2-4x faster)

**Last tested**: 12 January 2026 (ComfyUI v0.8.2@c623804 | Torch 2.9.1 | Tensorrt 10.14.1.48 | Python 3.12.3 | RTX5090 | CUDA 13.1 | Ubuntu 24.04)

<p align="center">
  <img src="assets/node_v3.png" style="height: 400px" />
</p>

## ⭐ Support
If you like my projects and wish to see updates and new features, please consider supporting me. It helps a lot! 

[![ComfyUI-QwenVL-Mod](https://img.shields.io/badge/ComfyUI--QwenVL--Mod-blue?style=flat-square)](https://github.com/huchukato/ComfyUI-QwenVL-Mod)
[![comfy-tagcomplete](https://img.shields.io/badge/comfy--tagcomplete-blue?style=flat-square)](https://github.com/huchukato/comfy-tagcomplete)
[![ComfyUI-HuggingFace](https://img.shields.io/badge/ComfyUI--HuggingFace-blue?style=flat-square)](https://github.com/huchukato/ComfyUI-HuggingFace)
[![ComfyUI-Rife-Tensorrt](https://img.shields.io/badge/ComfyUI--Rife--Tensorrt-blue?style=flat-square)](https://github.com/huchukato/ComfyUI-RIFE-TensorRT-Auto)
[![stemify-audio-splitter](https://img.shields.io/badge/stemify--audio--splitter-blue?style=flat-square)](https://github.com/huchukato/stemify-audio-splitter)
[![Discord](https://img.shields.io/discord/1578889783093231737?style=for-the-badge&logo=discord&logoColor=white&label=Discord&color=5865F2)](https://discord.gg/kFJ26Hvazm) <a href="https://ko-fi.com/S6S21U9QDE"><img src="https://ko-fi.com/img/githubbutton_sm.svg" height="28" alt="ko-fi"></a>

[![buy-me-coffees](https://i.imgur.com/3MDbAtw.png)](https://buymeacoffee.com/huchukato)
---

## ⏱️ Performance

_Note: The following results were benchmarked on FP16 engines inside ComfyUI, using 100 identical frames_

| Device |     Model     | Input Resolution (WxH) | Output Resolution (WxH) | FPS |
| :----: | :-----------: | :--------------------: | :---------------------: | :-: |
|  RTX5090  | 4x-UltraSharp |       512 x 512        |       2048 x 2048       |  12.7  |
|  RTX5090  | 4x-UltraSharp |       1280 x 1280      |       5120 x 5120       |  2.0  |
|  RTX4090  | 4x-UltraSharp |       512 x 512        |       2048 x 2048       |  6.7  |
|  RTX4090  | 4x-UltraSharp |       1280 x 1280      |       5120 x 5120       |  1.1  |
|  RTX3060  | 4x-UltraSharp |       512 x 512        |       2048 x 2048       |  2.2  |
|  RTX3060  | 4x-UltraSharp |       1280 x 1280      |       5120 x 5120       |  0.35  |

## 🚀 Installation

### 🎯 Fully Automatic Installation (Recommended)
This node features fully automatic CUDA detection and TensorRT installation!
When ComfyUI loads the node for the first time, it will:
1. Auto-detect your CUDA version (12 or 13)
2. Install the appropriate TensorRT packages automatically
3. Configure everything for seamless operation
No manual steps required! Just clone the repo and restart ComfyUI.

### 📦 Manual Installation Options
If you prefer manual installation or encounter issues:
Auto-install scripts:
```bash
# Linux/macOS
./install.sh

# Windows
install.bat

# Python (cross-platform)
python install.py
```

Manual requirements files:
```bash
# For CUDA 13 (RTX 50 series)
pip install -r requirements.txt

# For CUDA 12 (RTX 30/40 series) - LEGACY METHOD
pip install -r requirements_cu12.txt
```

💡 Note: The requirements_cu12.txt is provided as a legacy fallback method. The automatic installation is strongly recommended as it handles CUDA detection and package installation seamlessly.

### 📦 CUDA Toolkit Required
The node automatically detects your CUDA installation via CUDA_PATH or CUDA_HOME environment variables.

```
CUDA_PATH
```

```
CUDA_HOME
```

If CUDA is not detected, download from: [https://developer.nvidia.com/cuda-13-0-2-download-archive](https://developer.nvidia.com/cuda-13-0-2-download-archive)

## 🛠️ Supported Models

- These upscaler models have been tested to work with Tensorrt. Onnx are available [here](https://huggingface.co/yuvraj108c/ComfyUI-Upscaler-Onnx/tree/main)
- The exported tensorrt models support dynamic image resolutions from 256x256 to 2048x2048 px (e.g 960x540, 512x512, 1280x720 etc).

   - [4x-AnimeSharp](https://openmodeldb.info/models/4x-AnimeSharp)
   - [4x-UltraSharp](https://openmodeldb.info/models/4x-UltraSharp)
   - [4x-WTP-UDS-Esrgan](https://openmodeldb.info/models/4x-WTP-UDS-Esrgan)
   - [4x_NMKD-Siax_200k](https://openmodeldb.info/models/4x-NMKD-Siax-CX)
   - [4x_RealisticRescaler_100000_G](https://openmodeldb.info/models/4x-RealisticRescaler)
   - [4x_foolhardy_Remacri](https://openmodeldb.info/models/4x-Remacri)
   - [RealESRGAN_x4](https://openmodeldb.info/models/4x-realesrgan-x4plus)
   - [4xNomos2_otf_esrgan](https://openmodeldb.info/models/4x-Nomos2-otf-esrgan)
   - [4x-ClearRealityV1](https://openmodeldb.info/models/4x-ClearRealityV1)
   - [4x_UniversalUpscalerV2-Neutral_115000_swaG](https://openmodeldb.info/models/4x-UniversalUpscalerV2-Neutral)
   - [4x-UltraSharpV2_Lite](https://huggingface.co/Kim2091/UltraSharpV2) 

### 🎬 Recommended for Video

Since frames are upscaled independently, aggressive GAN models like `4x-UltraSharp` or `4x-AnimeSharp` can introduce slight frame-to-frame flicker on video. For more temporally stable results, prefer these smoother models:

   - **RealESRGAN_x4** — less aggressive sharpening, most stable choice for general video
   - **4xNomos2_otf_esrgan** — trained for realistic photos, smooth and stable output
   - **4x-ClearRealityV1** — lighter model, good quality/stability balance

Build the engine in `fp16` for these too: it's ~2x faster and doesn't add noticeable flicker compared to `fp32`.

## ☀️ Usage

- Load [example workflow](assets/tensorrt_upscaling_workflow.json) 
- Choose the appropriate model from the dropdown
- The tensorrt engine will be built automatically
- Load an image of resolution between 256-2048px; larger inputs are automatically resized before upscaling
- Set `resize_to` to resize the upscaled images to a fixed or custom resolution:
  - `2x` / `3x` / `4x` — scale the input by a fixed factor
  - `1080p` (1920×1080), `2K` (2560×1440), `4K` (3840×2160) — target a standard resolution, preserving aspect ratio
  - `custom` — specify an explicit `resize_width` / `resize_height`

## 🔧 Custom Models
- To export other ESRGAN models, you'll have to build the onnx model first, using [export_onnx.py](scripts/export_onnx.py) 
- Place the onnx model in `/ComfyUI/models/onnx/YOUR_MODEL.onnx`
- Then, add your model to this list [load_upscaler_config.json](load_upscaler_config.json)
- Finally, run the same workflow and choose your model
- If you've tested another working tensorrt model, let me know to add it officially to this node

## 🚨 Updates
### 12 January 2026
- Add more resizing scale factors
- Add custom resolution resizing

### 27 August 2025
- Support 4x-UltraSharpV2_Lite, 4x_UniversalUpscalerV2-Neutral_115000_swaG, 4x-ClearRealityV1
- Load models from config [PR#57](https://github.com/yuvraj108c/ComfyUI-Upscaler-Tensorrt/pull/57)

### 30 April 2025
- Merge https://github.com/yuvraj108c/ComfyUI-Upscaler-Tensorrt/pull/48 by @BiiirdPrograms to fix soft-lock by raising an error when input image dimensions unsupported
### 4 March 2025 (breaking)
- Automatic tensorrt engines are built from the workflow itself, to simplify the process for non-technical people
- Separate model loading and tensorrt processing into different nodes
- Optimise post processing
- Update onnx export script

## ⚠️ Known issues

- If you upgrade tensorrt version, you'll have to rebuild the engines
- Only models with ESRGAN architecture are currently working
- High ram usage when exporting `.pth` to `.onnx`

## 🤖 Environment tested

- Ubuntu 24.04, Debian 12
- Windows 11

## 👏 Credits

- [NVIDIA/Stable-Diffusion-WebUI-TensorRT](https://github.com/NVIDIA/Stable-Diffusion-WebUI-TensorRT)
- [comfyanonymous/ComfyUI](https://github.com/comfyanonymous/ComfyUI)

## License

[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
