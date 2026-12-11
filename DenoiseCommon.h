#pragma once

#include <cstdint>

enum DenoiseMode
{
    kModeWaveletsY0U0V0 = 0,
    kModeWaveletsRGB    = 1,
    kModeNonLocalMeans  = 2
};

enum InputSpace
{
    kSpaceSRGB          = 0,
    kSpaceLinear        = 1,
    kSpaceDaVinciInterm = 2,
    kSpaceUniformNoVST  = 3
};

enum ProfileMode
{
    kProfileAuto   = 0,
    kProfileManual = 1
};

enum ViewMode
{
    kViewDenoised = 0,
    kViewNoise    = 1,
    kViewOriginal = 2
};

struct DenoiseParams
{
    int mode;               // DenoiseMode
    int inputSpace;         // InputSpace
    int profileMode;        // ProfileMode
    int viewMode;           // ViewMode

    float strength;         // Overall noise multiplier (default 1.0)
    float poissonA;         // Poisson shot-noise coefficient a (manual mode)
    float gaussianB;        // Gaussian read-noise variance b (manual mode)
    float shadowsBias;      // VST shadow preservation bias (-1..+1)

    float lumaStrength;     // 0..2 (default 1.0)
    float chromaStrength;   // 0..2 (default 1.0)

    // Wavelet parameters
    int waveletScales;      // 3..6 (default 5)
    float fineScale;        // Scale 0 multiplier (default 1.0)
    float mediumScale;      // Scales 1-2 multiplier (default 1.0)
    float coarseScale;      // Scales 3+ multiplier (default 1.0)

    // Non-Local Means parameters
    int patchRadius;        // 1..4 (default 1 -> 3x3)
    int searchRadius;       // 2..9 (default 5 -> 11x11)
    float scattering;       // 0..4 (default 0.0 -> stride expansion for coarse noise)
    float centralWeight;    // 0..1 (default 0.1 -> detail recovery)

    float mix;              // Dry/wet blend 0..1
};

// Resolved noise profile (effective a, b after auto-estimation or manual + strength/bias)
struct ResolvedNoiseProfile
{
    float a;        // Effective Poisson slope
    float b;        // Effective Gaussian variance
    bool useVST;    // False when bypassing VST or when a is negligible
    float uniformSigma; // Used when !useVST
};

// CPU implementation entry points (implemented in DenoiseCPU.cpp)
void RunDenoiseCPU(
    int width,
    int height,
    int srcRowBytes,
    int dstRowBytes,
    const float* srcRGBA,
    float* dstRGBA,
    const DenoiseParams& params);

// CUDA implementation entry points (implemented in CudaKernel.cu)
struct CudaWorkspace;

CudaWorkspace* CreateCudaWorkspace();
void DestroyCudaWorkspace(CudaWorkspace* ws);

void RunDenoiseCUDA(
    void* cudaStream,
    CudaWorkspace* ws,
    int width,
    int height,
    const float* d_srcRGBA,
    float* d_dstRGBA,
    const DenoiseParams& params);
