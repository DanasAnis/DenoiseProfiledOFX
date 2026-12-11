#pragma once

#include "DenoiseCommon.h"
#include <cmath>
#include <algorithm>
#include <vector>

#ifdef __CUDACC__
#define DH_QUAL __host__ __device__ __forceinline__
#else
#define DH_QUAL inline
#endif

namespace dn
{

constexpr float kSqrt3Over2 = 1.224744871391589f; // sqrt(1.5)
constexpr float kInvSqrt3   = 0.5773502691896257f;
constexpr float kInvSqrt2   = 0.7071067811865475f;
constexpr float kInvSqrt6   = 0.4082482904638630f;

// DaVinci Intermediate constants
constexpr float kDI_A       = 0.0075f;
constexpr float kDI_B       = 7.0f;
constexpr float kDI_C       = 0.07329248f;
constexpr float kDI_M       = 10.44426855f;
constexpr float kDI_LIN_CUT = 0.00262409f;
constexpr float kDI_LOG_CUT = 0.02740668f;

// Exact theoretical noise std of B3-spline a-trous detail bands for unit-variance white noise
DH_QUAL float WaveletBandSigma(int scale)
{
    switch (scale)
    {
        case 0: return 0.890796f;
        case 1: return 0.200664f;
        case 2: return 0.085507f;
        case 3: return 0.041217f;
        case 4: return 0.020425f;
        case 5: return 0.010185f;
        default: return 0.00509f;
    }
}

DH_QUAL float ScaleBandMultiplier(int scale, float fine, float medium, float coarse)
{
    if (scale == 0) return fine;
    if (scale <= 2) return medium;
    return coarse;
}

DH_QUAL float ClampF(float v, float lo, float hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

// Input transfer: display/log -> linear
DH_QUAL float ToLinear(float x, int inputSpace)
{
    if (inputSpace == kSpaceSRGB)
    {
        float s = x < 0.0f ? -1.0f : 1.0f;
        float a = fabsf(x);
        float lin = (a <= 0.04045f) ? (a / 12.92f) : powf((a + 0.055f) / 1.055f, 2.4f);
        return s * lin;
    }
    if (inputSpace == kSpaceDaVinciInterm)
    {
        if (x <= kDI_LOG_CUT) return x / kDI_M;
        return exp2f(x / kDI_C - kDI_B) - kDI_A;
    }
    return x; // Linear or UniformNoVST
}

// Output transfer: linear -> display/log
DH_QUAL float FromLinear(float x, int inputSpace)
{
    if (inputSpace == kSpaceSRGB)
    {
        float s = x < 0.0f ? -1.0f : 1.0f;
        float a = fabsf(x);
        float enc = (a <= 0.0031308f) ? (a * 12.92f) : (1.055f * powf(a, 1.0f / 2.4f) - 0.055f);
        return s * enc;
    }
    if (inputSpace == kSpaceDaVinciInterm)
    {
        if (x <= kDI_LIN_CUT) return x * kDI_M;
        return (log2f(x + kDI_A) + kDI_B) * kDI_C;
    }
    return x;
}

// Per-channel resolved profile passed to kernels
struct ChannelProfile3
{
    float a[3];
    float b[3];
    float sigma2[3];       // b / (a*a)
    float invUniformSig[3];
    float uniformSig[3];
    int useVST[3];
    float mfWeight;        // Makitalo-Foi unbiased inverse weight (0..1)
};

// Generalized Anscombe Forward VST -> unit variance noise
DH_QUAL float ForwardVST(float x, int c, const ChannelProfile3& p)
{
    if (!p.useVST[c])
    {
        return x * p.invUniformSig[c];
    }
    float u = x / p.a[c] + 0.375f + p.sigma2[c];
    if (u <= 0.0f) return 0.0f;
    return 2.0f * sqrtf(u);
}

// Exact Unbiased Inverse Generalized Anscombe Transform (Makitalo & Foi 2013)
DH_QUAL float InverseVST(float y, int c, const ChannelProfile3& p)
{
    if (!p.useVST[c])
    {
        return y * p.uniformSig[c];
    }
    float zAlg = 0.25f * y * y - 0.375f - p.sigma2[c];
    float z;
    if (y >= kSqrt3Over2 && p.mfWeight > 0.0f)
    {
        float invY  = 1.0f / y;
        float invY2 = invY * invY;
        float invY3 = invY2 * invY;
        float zMF = 0.25f * y * y
                  + 0.25f * kSqrt3Over2 * invY
                  - 1.375f * invY2
                  + 0.625f * kSqrt3Over2 * invY3
                  - 0.125f
                  - p.sigma2[c];
        z = zAlg + p.mfWeight * (zMF - zAlg);
    }
    else
    {
        z = zAlg;
    }
    return p.a[c] * z;
}

// Orthonormal Y0U0V0 color transform (preserves isotropic unit noise variance)
DH_QUAL void RGBToY0U0V0(float r, float g, float b, float& y0, float& u0, float& v0)
{
    y0 = kInvSqrt3 * (r + g + b);
    u0 = kInvSqrt2 * (r - b);
    v0 = kInvSqrt6 * (r - 2.0f * g + b);
}

DH_QUAL void Y0U0V0ToRGB(float y0, float u0, float v0, float& r, float& g, float& b)
{
    r = kInvSqrt3 * y0 + kInvSqrt2 * u0 + kInvSqrt6 * v0;
    g = kInvSqrt3 * y0                  - 2.0f * kInvSqrt6 * v0;
    b = kInvSqrt3 * y0 - kInvSqrt2 * u0 + kInvSqrt6 * v0;
}

DH_QUAL int MirrorIndex(int idx, int size)
{
    if (size <= 1) return 0;
    if (idx < 0)
    {
        idx = -idx;
        if (idx >= size) idx = size - 1;
    }
    else if (idx >= size)
    {
        idx = 2 * size - 2 - idx;
        if (idx < 0) idx = 0;
    }
    return idx;
}

// Build ChannelProfile3 from raw per-channel (a, b) + user params
inline ChannelProfile3 FinalizeProfile(const float rawA[3], const float rawB[3], const DenoiseParams& params)
{
    ChannelProfile3 out{};
    const float str2 = params.strength * params.strength;
    const bool bypassVST = (params.inputSpace == kSpaceUniformNoVST);

    // Makitalo-Foi bias correction scales smoothly with luma/overall denoising activity
    float activeFrac = ClampF(0.5f * (params.lumaStrength + params.chromaStrength), 0.0f, 1.0f);
    if (params.mode == kModeWaveletsY0U0V0)
        activeFrac = ClampF(params.lumaStrength, 0.0f, 1.0f);
    out.mfWeight = activeFrac;

    for (int c = 0; c < 3; ++c)
    {
        float a = (bypassVST ? 0.0f : std::max(0.0f, rawA[c])) * str2;
        float b = std::max(0.0f, rawB[c]) * str2;

        // Apply shadow preservation bias (darktable's shadows slider)
        if (params.shadowsBias > 0.0f)
        {
            b += params.shadowsBias * (a * 0.05f + 1.5e-5f * str2);
        }
        else if (params.shadowsBias < 0.0f)
        {
            b *= std::max(0.05f, 1.0f + 0.9f * params.shadowsBias);
        }

        // Guard against zero noise
        if (a < 1e-8f && b < 1e-10f)
        {
            b = 1e-10f;
        }

        // Use VST when Poisson component is meaningful and sigma2 stays within float32 precision
        bool useVST = (!bypassVST) && (a >= 1e-7f) && ((b / (a * a)) <= 5e4f);
        if (useVST)
        {
            out.useVST[c] = 1;
            out.a[c] = a;
            out.b[c] = b;
            out.sigma2[c] = b / (a * a);
            out.uniformSig[c] = 1.0f;
            out.invUniformSig[c] = 1.0f;
        }
        else
        {
            float sig = sqrtf(std::max(b + 0.18f * a, 1e-10f));
            out.useVST[c] = 0;
            out.a[c] = 0.0f;
            out.b[c] = sig * sig;
            out.sigma2[c] = 0.0f;
            out.uniformSig[c] = sig;
            out.invUniformSig[c] = 1.0f / sig;
        }
    }
    return out;
}

// Host-side robust Poisson-Gaussian estimator from collected (mean, |hh1|) samples
struct NoiseSample
{
    float mean;
    float absHH;
};

inline void FitPoissonGaussianChannel(
    std::vector<NoiseSample>& samples,
    bool uniformOnly,
    float& outA,
    float& outB)
{
    constexpr float kInvMadFactor = 1.0f / 0.6744897501960817f;

    if (samples.size() < 32)
    {
        outA = 0.0f;
        outB = 1e-6f;
        return;
    }

    if (uniformOnly || samples.size() < 96)
    {
        size_t mid = samples.size() / 2;
        std::nth_element(samples.begin(), samples.begin() + mid, samples.end(),
                         [](const NoiseSample& x, const NoiseSample& y) { return x.absHH < y.absHH; });
        float sigma = samples[mid].absHH * kInvMadFactor;
        outA = 0.0f;
        outB = std::max(sigma * sigma, 1e-9f);
        return;
    }

    std::sort(samples.begin(), samples.end(),
              [](const NoiseSample& x, const NoiseSample& y) { return x.mean < y.mean; });

    const int numBins = 8;
    float binM[numBins];
    float binV[numBins];
    int validBins = 0;

    const size_t n = samples.size();
    for (int b = 0; b < numBins; ++b)
    {
        size_t start = (b * n) / numBins;
        size_t end   = ((b + 1) * n) / numBins;
        if (end <= start + 4) continue;

        size_t midIdx = start + (end - start) / 2;
        float medM = samples[midIdx].mean;

        std::vector<float> hh;
        hh.reserve(end - start);
        for (size_t i = start; i < end; ++i) hh.push_back(samples[i].absHH);
        size_t hMid = hh.size() / 2;
        std::nth_element(hh.begin(), hh.begin() + hMid, hh.end());
        float sigma = hh[hMid] * kInvMadFactor;

        binM[validBins] = std::max(0.0f, medM);
        binV[validBins] = sigma * sigma;
        ++validBins;
    }

    if (validBins < 2)
    {
        outA = 0.0f;
        outB = (validBins == 1) ? std::max(binV[0], 1e-9f) : 1e-6f;
        return;
    }

    // Theil-Sen median slope across bin pairs
    std::vector<float> slopes;
    slopes.reserve(validBins * validBins);
    for (int i = 0; i < validBins; ++i)
    {
        for (int j = i + 1; j < validBins; ++j)
        {
            float dm = binM[j] - binM[i];
            if (dm > 1e-4f)
            {
                slopes.push_back((binV[j] - binV[i]) / dm);
            }
        }
    }

    float a = 0.0f;
    if (!slopes.empty())
    {
        size_t sm = slopes.size() / 2;
        std::nth_element(slopes.begin(), slopes.begin() + sm, slopes.end());
        a = std::max(0.0f, slopes[sm]);
    }

    // Robust median intercept
    std::vector<float> intercepts;
    intercepts.reserve(validBins);
    for (int i = 0; i < validBins; ++i)
    {
        intercepts.push_back(binV[i] - a * binM[i]);
    }
    size_t im = intercepts.size() / 2;
    std::nth_element(intercepts.begin(), intercepts.begin() + im, intercepts.end());
    float b = std::max(0.0f, intercepts[im]);

    // Sanity clamp to avoid extreme outliers
    outA = ClampF(a, 0.0f, 0.25f);
    outB = ClampF(b, 0.0f, 0.25f);
    if (outA < 1e-8f && outB < 1e-9f) outB = 1e-9f;
}

} // namespace dn
