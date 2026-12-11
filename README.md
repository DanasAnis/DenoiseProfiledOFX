# DenoiseProfiledOFX

**DenoiseProfiledOFX** is an open-source **OpenFX 1.4** spatial denoising plugin featuring Poisson-Gaussian variance stabilization, orthonormal `Y0U0V0` / `RGB` à-trous wavelets, and Non-Local Means (NLM), with zero-copy **NVIDIA CUDA** GPU rendering and a multi-threaded **CPU** fallback.

It is an independent, clean-room C++/CUDA implementation modeled after the variance-stabilized denoising workflow popularized by darktable's *denoise (profiled)* module (not affiliated with the darktable project).

> **Intended Use:** This plugin was originally created for **still RAW photo denoising in DaVinci Resolve 21's RAW Photo Editor**, aiming for a more natural-looking grain and detail balance than the built-in denoisers. While it also runs on video clips, it is a strictly spatial (per-frame) denoiser with no temporal processing, so results on moving video footage may be less satisfactory than dedicated temporal video denoisers.

---

## Features

- **Variance-Stabilized Noise Model (Generalized Anscombe VST):**
  - Forward Generalized Anscombe Transform converts signal-dependent Poisson (shot) + Gaussian (read) noise into uniform unit-variance noise.
  - Exact unbiased inverse transform (Mäkitalo & Foi, 2013) with adjustable **Shadows Bias** control.
  - Supports **sRGB**, **Linear**, **DaVinci Intermediate**, and **Uniform (No VST)** input color spaces.
- **Auto & Manual Noise Profiling:**
  - **Auto** mode estimates per-channel noise parameters directly from the image using wavelet detail subbands.
  - **Manual** mode exposes Poisson (`a`) and Gaussian (`b`) noise profile controls.
- **Three Denoising Modes:**
  - **Wavelets (Y0U0V0):** Orthonormal luma/chroma separation with independent **Luma** and **Chroma** strength controls plus per-scale tuning (**Fine**, **Medium**, **Coarse**, and number of wavelet scales).
  - **Wavelets (RGB):** Per-channel B3-spline à-trous wavelet shrinkage.
  - **Non-Local Means (NLM):** Patch-based denoising with configurable **Patch Radius**, **Search Radius**, **Scattering**, and **Central Pixel Weight**.
- **GPU & CPU Execution:**
  - Zero-copy **NVIDIA CUDA** path for 32-bit float OpenFX GPU hosts (such as DaVinci Resolve).
  - Multi-threaded **CPU** fallback supporting **32-bit float**, **16-bit**, and **8-bit** RGBA frames.
- **Inspection & Blending:**
  - Wet/dry **Mix** slider and **View Mode** (Denoised / Original / Noise Residual) for tuning detail retention.

---

## Building & Installing (Linux)

### Prerequisites

- GCC / G++ with C++17 support
- **NVIDIA CUDA Toolkit** (`nvcc`, default `CUDAPATH=/usr/local/cuda`)
- **OpenFX 1.4 C++ Support Library** (default `OFX_SDK=/opt/resolve/Developer/OpenFX`; override with `OFX_SDK=/path/to/openfx`)

### Build

```bash
make
```

Override paths if your OpenFX SDK or CUDA Toolkit are installed elsewhere:

```bash
make OFX_SDK=/path/to/OpenFX CUDAPATH=/usr/local/cuda
```

### Install

```bash
make install
```

This installs `DenoiseProfiled.ofx.bundle` into `/usr/OFX/Plugins/`. Restart your OpenFX host (e.g., DaVinci Resolve, Lightworks, Natron) to load the plugin.

To clean local build artifacts:

```bash
make clean
```

---

## Contributing

Contributions, bug reports, OpenCL/Vulkan/Metal GPU ports, CMake build support, and cross-platform improvements are very welcome! Feel free to open an issue or submit a pull request.

---

## License & Third-Party Notices

- **DenoiseProfiledOFX** source code is licensed under the **[MIT License](LICENSE)**.
- Built against the **OpenFX** C/C++ Support Library (BSD-3-Clause) and the **NVIDIA CUDA Toolkit** (provided by the user at build time; not redistributed in this repository).
- Independent clean-room implementation inspired by published Poisson-Gaussian VST denoising literature (Mäkitalo & Foi, 2013) and darktable's profiled denoising workflow.

## Disclaimer

> This project was created with AI assistance (Google Gemini) to solve my own photo and video workflow needs and is shared publicly in the hope that others find it useful and may want to improve it. All code and tools are provided "as is" under the MIT License, without warranty of any kind. Use at your own risk — please back up important projects before testing.
