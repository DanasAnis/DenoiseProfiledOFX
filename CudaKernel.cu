#include "DenoiseCommon.h"
#include "DenoiseMath.h"

#include <cuda_runtime.h>
#include <cmath>
#include <vector>
#include <mutex>
#include <algorithm>

namespace
{

struct GpuNoiseSample
{
    float mean[3];
    float absHH[3];
    unsigned char valid[3];
    unsigned char pad;
};

constexpr int kMaxSampleGridX = 128;
constexpr int kMaxSampleGridY = 96;
constexpr int kMaxSamples     = kMaxSampleGridX * kMaxSampleGridY;

__global__ void ExtractNoiseSamplesKernel(
    int width,
    int height,
    int stride,
    int gridW,
    int gridH,
    int inputSpace,
    const float4* __restrict__ src,
    GpuNoiseSample* __restrict__ outSamples)
{
    int gx = blockIdx.x * blockDim.x + threadIdx.x;
    int gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= gridW || gy >= gridH) return;

    int idx = gy * gridW + gx;
    GpuNoiseSample s{};

    int x = gx * stride;
    int y = gy * stride;
    if (x + 2 >= width || y + 2 >= height)
    {
        outSamples[idx] = s;
        return;
    }

    float4 p00 = src[y * width + x];
    float4 p02 = src[y * width + (x + 2)];
    float4 p20 = src[(y + 2) * width + x];
    float4 p22 = src[(y + 2) * width + (x + 2)];

    const float hiClip = (inputSpace == kSpaceLinear) ? 8.0f : 0.98f;
    const float loClip = -0.05f;
    const bool checkClip = (inputSpace != kSpaceLinear && inputSpace != kSpaceUniformNoVST);

    float v00[3] = { p00.x, p00.y, p00.z };
    float v02[3] = { p02.x, p02.y, p02.z };
    float v20[3] = { p20.x, p20.y, p20.z };
    float v22[3] = { p22.x, p22.y, p22.z };

    for (int c = 0; c < 3; ++c)
    {
        if (!isfinite(v00[c]) || !isfinite(v02[c]) || !isfinite(v20[c]) || !isfinite(v22[c]))
            continue;
        if (checkClip)
        {
            if (v00[c] >= hiClip || v02[c] >= hiClip || v20[c] >= hiClip || v22[c] >= hiClip ||
                v00[c] <= loClip || v02[c] <= loClip || v20[c] <= loClip || v22[c] <= loClip)
                continue;
        }
        float l00 = dn::ToLinear(v00[c], inputSpace);
        float l02 = dn::ToLinear(v02[c], inputSpace);
        float l20 = dn::ToLinear(v20[c], inputSpace);
        float l22 = dn::ToLinear(v22[c], inputSpace);

        s.mean[c]  = 0.25f * (l00 + l02 + l20 + l22);
        s.absHH[c] = 0.5f * fabsf(l00 - l02 - l20 + l22);
        s.valid[c] = 1;
    }

    outSamples[idx] = s;
}

__global__ void PreprocessVSTKernel(
    int width,
    int height,
    int inputSpace,
    int toY0U0V0,
    dn::ChannelProfile3 prof,
    const float4* __restrict__ src,
    float4* __restrict__ vstOut)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int idx = y * width + x;
    float4 p = src[idx];
    float r = dn::ForwardVST(dn::ToLinear(p.x, inputSpace), 0, prof);
    float g = dn::ForwardVST(dn::ToLinear(p.y, inputSpace), 1, prof);
    float b = dn::ForwardVST(dn::ToLinear(p.z, inputSpace), 2, prof);

    if (toY0U0V0)
    {
        float y0, u0, v0;
        dn::RGBToY0U0V0(r, g, b, y0, u0, v0);
        vstOut[idx] = make_float4(y0, u0, v0, 0.0f);
    }
    else
    {
        vstOut[idx] = make_float4(r, g, b, 0.0f);
    }
}

__global__ void ATrousHorizKernel(
    int width,
    int height,
    int step,
    const float4* __restrict__ in,
    float4* __restrict__ out)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int row = y * width;
    float4 a = in[row + dn::MirrorIndex(x - 2 * step, width)];
    float4 b = in[row + dn::MirrorIndex(x - step,     width)];
    float4 c = in[row + x];
    float4 d = in[row + dn::MirrorIndex(x + step,     width)];
    float4 e = in[row + dn::MirrorIndex(x + 2 * step, width)];

    out[row + x] = make_float4(
        (a.x + 4.0f * b.x + 6.0f * c.x + 4.0f * d.x + e.x) * 0.0625f,
        (a.y + 4.0f * b.y + 6.0f * c.y + 4.0f * d.y + e.y) * 0.0625f,
        (a.z + 4.0f * b.z + 6.0f * c.z + 4.0f * d.z + e.z) * 0.0625f,
        0.0f);
}

__global__ void ATrousVertAndDetailKernel(
    int width,
    int height,
    int step,
    const float4* __restrict__ curr,
    const float4* __restrict__ horiz,
    float4* __restrict__ nextOut,
    float4* __restrict__ detailOut)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float4 a = horiz[dn::MirrorIndex(y - 2 * step, height) * width + x];
    float4 b = horiz[dn::MirrorIndex(y - step,     height) * width + x];
    float4 c = horiz[y * width + x];
    float4 d = horiz[dn::MirrorIndex(y + step,     height) * width + x];
    float4 e = horiz[dn::MirrorIndex(y + 2 * step, height) * width + x];

    float4 blurred = make_float4(
        (a.x + 4.0f * b.x + 6.0f * c.x + 4.0f * d.x + e.x) * 0.0625f,
        (a.y + 4.0f * b.y + 6.0f * c.y + 4.0f * d.y + e.y) * 0.0625f,
        (a.z + 4.0f * b.z + 6.0f * c.z + 4.0f * d.z + e.z) * 0.0625f,
        0.0f);

    int idx = y * width + x;
    float4 orig = curr[idx];
    nextOut[idx] = blurred;
    detailOut[idx] = make_float4(
        orig.x - blurred.x,
        orig.y - blurred.y,
        orig.z - blurred.z,
        0.0f);
}

__device__ __forceinline__ float BayesShrinkDev(float d, float localEnergy, float sigmaN)
{
    if (sigmaN <= 1e-7f) return d;
    float varN = sigmaN * sigmaN;
    float sigVar = fmaxf(localEnergy - varN, 0.0f);
    float sigStd = sqrtf(sigVar);
    float th = (sigStd > 1e-6f) ? fminf(varN / sigStd, 3.5f * sigmaN) : (3.5f * sigmaN);
    float ad = fabsf(d);
    if (ad <= th) return 0.0f;
    return (d > 0.0f ? 1.0f : -1.0f) * (ad - th);
}

__global__ void WaveletShrinkAccumKernel(
    int width,
    int height,
    int useY0U0V0,
    int firstScale,
    float sig0,
    float sig1,
    float sig2,
    const float4* __restrict__ detail,
    float4* __restrict__ accum)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int ym = dn::MirrorIndex(y - 1, height);
    int yp = dn::MirrorIndex(y + 1, height);
    int xm = dn::MirrorIndex(x - 1, width);
    int xp = dn::MirrorIndex(x + 1, width);

    int ys[3] = { ym, y, yp };
    int xs[3] = { xm, x, xp };

    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f;
    #pragma unroll
    for (int ry = 0; ry < 3; ++ry)
    {
        int rowOff = ys[ry] * width;
        #pragma unroll
        for (int rx = 0; rx < 3; ++rx)
        {
            float4 p = detail[rowOff + xs[rx]];
            e0 += p.x * p.x;
            e1 += p.y * p.y;
            e2 += p.z * p.z;
        }
    }
    e0 *= (1.0f / 9.0f);
    e1 *= (1.0f / 9.0f);
    e2 *= (1.0f / 9.0f);

    int idx = y * width + x;
    float4 d = detail[idx];

    float o0 = BayesShrinkDev(d.x, e0, sig0);
    float o1, o2;
    if (useY0U0V0)
    {
        if (sig1 <= 1e-7f)
        {
            o1 = d.y;
            o2 = d.z;
        }
        else
        {
            float varC = 2.0f * sig1 * sig1;
            float sigVar = fmaxf((e1 + e2) - varC, 0.0f);
            float sigStd = sqrtf(0.5f * sigVar);
            float th = (sigStd > 1e-6f)
                ? fminf((sig1 * sig1) / sigStd, 3.5f * sig1)
                : (3.5f * sig1);
            float mag = sqrtf(d.y * d.y + d.z * d.z);
            float sc = (mag > th && mag > 1e-12f) ? ((mag - th) / mag) : 0.0f;
            o1 = d.y * sc;
            o2 = d.z * sc;
        }
    }
    else
    {
        o1 = BayesShrinkDev(d.y, e1, sig1);
        o2 = BayesShrinkDev(d.z, e2, sig2);
    }

    if (firstScale)
    {
        accum[idx] = make_float4(o0, o1, o2, 0.0f);
    }
    else
    {
        float4 cur = accum[idx];
        accum[idx] = make_float4(cur.x + o0, cur.y + o1, cur.z + o2, 0.0f);
    }
}

__global__ void WaveletReconstructPostKernel(
    int width,
    int height,
    int useY0U0V0,
    int inputSpace,
    int viewMode,
    float mix,
    dn::ChannelProfile3 prof,
    const float4* __restrict__ residual,
    const float4* __restrict__ accum,
    const float4* __restrict__ src,
    float4* __restrict__ dst)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int idx = y * width + x;
    float4 res = residual[idx];
    float4 acc = accum[idx];

    float c0 = res.x + acc.x;
    float c1 = res.y + acc.y;
    float c2 = res.z + acc.z;

    float r, g, b;
    if (useY0U0V0)
    {
        dn::Y0U0V0ToRGB(c0, c1, c2, r, g, b);
    }
    else
    {
        r = c0; g = c1; b = c2;
    }

    float4 sp = src[idx];
    float dr = dn::FromLinear(dn::InverseVST(r, 0, prof), inputSpace);
    float dg = dn::FromLinear(dn::InverseVST(g, 1, prof), inputSpace);
    float db = dn::FromLinear(dn::InverseVST(b, 2, prof), inputSpace);

    if (!isfinite(dr)) dr = sp.x;
    if (!isfinite(dg)) dg = sp.y;
    if (!isfinite(db)) db = sp.z;

    float outR = sp.x + mix * (dr - sp.x);
    float outG = sp.y + mix * (dg - sp.y);
    float outB = sp.z + mix * (db - sp.z);

    if (viewMode == kViewNoise)
    {
        outR = 0.5f + 5.0f * (sp.x - outR);
        outG = 0.5f + 5.0f * (sp.y - outG);
        outB = 0.5f + 5.0f * (sp.z - outB);
    }

    dst[idx] = make_float4(outR, outG, outB, sp.w);
}

// --- Non-Local Means CUDA kernels ---

__global__ void NLMInitAccumKernel(
    int width,
    int height,
    float wCenter,
    const float4* __restrict__ vst,
    float4* __restrict__ accum)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int idx = y * width + x;
    float4 p = vst[idx];
    accum[idx] = make_float4(p.x * wCenter, p.y * wCenter, p.z * wCenter, wCenter);
}

__global__ void NLMSqDiffKernel(
    int width,
    int height,
    int sdx,
    int sdy,
    const float4* __restrict__ vst,
    float* __restrict__ diffOut)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int x2 = dn::MirrorIndex(x + sdx, width);
    int y2 = dn::MirrorIndex(y + sdy, height);
    float4 p1 = vst[y * width + x];
    float4 p2 = vst[y2 * width + x2];

    float dr = p1.x - p2.x;
    float dg = p1.y - p2.y;
    float db = p1.z - p2.z;
    diffOut[y * width + x] = dr * dr + dg * dg + db * db;
}

__global__ void BoxHorizKernel(
    int width,
    int height,
    int P,
    const float* __restrict__ in,
    float* __restrict__ out)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int row = y * width;
    float sum = 0.0f;
    for (int k = -P; k <= P; ++k)
    {
        sum += in[row + dn::MirrorIndex(x + k, width)];
    }
    out[row + x] = sum / static_cast<float>(2 * P + 1);
}

__global__ void BoxVertKernel(
    int width,
    int height,
    int P,
    const float* __restrict__ in,
    float* __restrict__ out)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int k = -P; k <= P; ++k)
    {
        sum += in[dn::MirrorIndex(y + k, height) * width + x];
    }
    out[y * width + x] = sum / static_cast<float>(2 * P + 1);
}

__global__ void NLMAccumSymmetricKernel(
    int width,
    int height,
    int sdx,
    int sdy,
    float invH2,
    const float4* __restrict__ vst,
    const float* __restrict__ dist,
    float4* __restrict__ accum)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int idx = y * width + x;
    int xp = dn::MirrorIndex(x + sdx, width);
    int yp = dn::MirrorIndex(y + sdy, height);
    int xm = dn::MirrorIndex(x - sdx, width);
    int ym = dn::MirrorIndex(y - sdy, height);

    float dp = fmaxf(dist[idx] - 6.0f, 0.0f);
    float wp = expf(-dp * invH2);

    float dm = fmaxf(dist[ym * width + xm] - 6.0f, 0.0f);
    float wm = expf(-dm * invH2);

    float4 pp = vst[yp * width + xp];
    float4 pm = vst[ym * width + xm];
    float4 acc = accum[idx];

    acc.x += wp * pp.x + wm * pm.x;
    acc.y += wp * pp.y + wm * pm.y;
    acc.z += wp * pp.z + wm * pm.z;
    acc.w += wp + wm;
    accum[idx] = acc;
}

__global__ void NLMPostprocessKernel(
    int width,
    int height,
    int inputSpace,
    int viewMode,
    float lumaBlend,
    float chromaBlend,
    float mix,
    dn::ChannelProfile3 prof,
    const float4* __restrict__ vstOrig,
    const float4* __restrict__ accum,
    const float4* __restrict__ src,
    float4* __restrict__ dst)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int idx = y * width + x;
    float4 acc = accum[idx];
    float invW = 1.0f / fmaxf(acc.w, 1e-8f);
    float r = acc.x * invW;
    float g = acc.y * invW;
    float b = acc.z * invW;

    if (lumaBlend < 0.999f || chromaBlend < 0.999f)
    {
        float4 orig = vstOrig[idx];
        float oy, ou, ov, dy, du, dv;
        dn::RGBToY0U0V0(orig.x, orig.y, orig.z, oy, ou, ov);
        dn::RGBToY0U0V0(r, g, b, dy, du, dv);
        float fy = oy + lumaBlend * (dy - oy);
        float fu = ou + chromaBlend * (du - ou);
        float fv = ov + chromaBlend * (dv - ov);
        dn::Y0U0V0ToRGB(fy, fu, fv, r, g, b);
    }

    float4 sp = src[idx];
    float dr = dn::FromLinear(dn::InverseVST(r, 0, prof), inputSpace);
    float dg = dn::FromLinear(dn::InverseVST(g, 1, prof), inputSpace);
    float db = dn::FromLinear(dn::InverseVST(b, 2, prof), inputSpace);

    if (!isfinite(dr)) dr = sp.x;
    if (!isfinite(dg)) dg = sp.y;
    if (!isfinite(db)) db = sp.z;

    float outR = sp.x + mix * (dr - sp.x);
    float outG = sp.y + mix * (dg - sp.y);
    float outB = sp.z + mix * (db - sp.z);

    if (viewMode == kViewNoise)
    {
        outR = 0.5f + 5.0f * (sp.x - outR);
        outG = 0.5f + 5.0f * (sp.y - outG);
        outB = 0.5f + 5.0f * (sp.z - outB);
    }

    dst[idx] = make_float4(outR, outG, outB, sp.w);
}

} // namespace

struct CudaWorkspace
{
    std::mutex mtx;
    size_t capacityPix = 0;
    cudaStream_t lastStream = nullptr;

    float4* d_bufA = nullptr; // curr / vstOrig
    float4* d_bufB = nullptr; // next
    float4* d_bufC = nullptr; // horiz tmp
    float4* d_bufD = nullptr; // detail
    float4* d_bufE = nullptr; // accum

    float* d_scalarA = nullptr; // NLM diff
    float* d_scalarB = nullptr; // NLM box tmp
    float* d_scalarC = nullptr; // NLM dist

    GpuNoiseSample* d_samples = nullptr;
    std::vector<GpuNoiseSample> h_samples;

    void FreeAll()
    {
        if (d_bufA) { cudaFree(d_bufA); d_bufA = nullptr; }
        if (d_bufB) { cudaFree(d_bufB); d_bufB = nullptr; }
        if (d_bufC) { cudaFree(d_bufC); d_bufC = nullptr; }
        if (d_bufD) { cudaFree(d_bufD); d_bufD = nullptr; }
        if (d_bufE) { cudaFree(d_bufE); d_bufE = nullptr; }
        if (d_scalarA) { cudaFree(d_scalarA); d_scalarA = nullptr; }
        if (d_scalarB) { cudaFree(d_scalarB); d_scalarB = nullptr; }
        if (d_scalarC) { cudaFree(d_scalarC); d_scalarC = nullptr; }
        if (d_samples) { cudaFree(d_samples); d_samples = nullptr; }
        capacityPix = 0;
    }

    bool EnsureCapacity(size_t nPix, bool needNLM)
    {
        if (!d_samples)
        {
            if (cudaMalloc(&d_samples, kMaxSamples * sizeof(GpuNoiseSample)) != cudaSuccess)
                return false;
            h_samples.resize(kMaxSamples);
        }

        if (nPix > capacityPix)
        {
            if (d_bufA) { cudaFree(d_bufA); d_bufA = nullptr; }
            if (d_bufB) { cudaFree(d_bufB); d_bufB = nullptr; }
            if (d_bufC) { cudaFree(d_bufC); d_bufC = nullptr; }
            if (d_bufD) { cudaFree(d_bufD); d_bufD = nullptr; }
            if (d_bufE) { cudaFree(d_bufE); d_bufE = nullptr; }
            if (d_scalarA) { cudaFree(d_scalarA); d_scalarA = nullptr; }
            if (d_scalarB) { cudaFree(d_scalarB); d_scalarB = nullptr; }
            if (d_scalarC) { cudaFree(d_scalarC); d_scalarC = nullptr; }

            if (cudaMalloc(&d_bufA, nPix * sizeof(float4)) != cudaSuccess ||
                cudaMalloc(&d_bufB, nPix * sizeof(float4)) != cudaSuccess ||
                cudaMalloc(&d_bufC, nPix * sizeof(float4)) != cudaSuccess ||
                cudaMalloc(&d_bufD, nPix * sizeof(float4)) != cudaSuccess ||
                cudaMalloc(&d_bufE, nPix * sizeof(float4)) != cudaSuccess)
            {
                FreeAll();
                return false;
            }
            capacityPix = nPix;
        }

        if (needNLM && !d_scalarA)
        {
            if (cudaMalloc(&d_scalarA, capacityPix * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_scalarB, capacityPix * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_scalarC, capacityPix * sizeof(float)) != cudaSuccess)
            {
                if (d_scalarA) { cudaFree(d_scalarA); d_scalarA = nullptr; }
                if (d_scalarB) { cudaFree(d_scalarB); d_scalarB = nullptr; }
                if (d_scalarC) { cudaFree(d_scalarC); d_scalarC = nullptr; }
                return false;
            }
        }
        return true;
    }

    ~CudaWorkspace()
    {
        FreeAll();
    }
};

CudaWorkspace* CreateCudaWorkspace()
{
    return new CudaWorkspace();
}

void DestroyCudaWorkspace(CudaWorkspace* ws)
{
    delete ws;
}

void RunDenoiseCUDA(
    void* cudaStreamPtr,
    CudaWorkspace* ws,
    int width,
    int height,
    const float* d_srcRGBA,
    float* d_dstRGBA,
    const DenoiseParams& params)
{
    if (width <= 0 || height <= 0 || !d_srcRGBA || !d_dstRGBA || !ws) return;

    cudaStream_t stream = static_cast<cudaStream_t>(cudaStreamPtr);
    const size_t nPix = static_cast<size_t>(width) * height;
    const float4* src4 = reinterpret_cast<const float4*>(d_srcRGBA);
    float4* dst4       = reinterpret_cast<float4*>(d_dstRGBA);

    if (params.viewMode == kViewOriginal || params.mix <= 1e-6f || params.strength <= 1e-6f)
    {
        cudaMemcpyAsync(dst4, src4, nPix * sizeof(float4), cudaMemcpyDeviceToDevice, stream);
        return;
    }

    std::lock_guard<std::mutex> lock(ws->mtx);
    if (ws->lastStream != nullptr && ws->lastStream != stream)
    {
        cudaStreamSynchronize(ws->lastStream);
    }
    ws->lastStream = stream;

    const bool isNLM = (params.mode == kModeNonLocalMeans);
    if (!ws->EnsureCapacity(nPix, isNLM))
    {
        cudaMemcpyAsync(dst4, src4, nPix * sizeof(float4), cudaMemcpyDeviceToDevice, stream);
        return;
    }

    dim3 block(16, 16, 1);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y, 1);

    // 1. Resolve noise profile (Auto or Manual)
    float rawA[3] = { params.poissonA, params.poissonA, params.poissonA };
    float rawB[3] = { params.gaussianB, params.gaussianB, params.gaussianB };

    if (params.profileMode == kProfileAuto && width >= 8 && height >= 8)
    {
        int stride = static_cast<int>(std::sqrt(static_cast<double>(width * height) / kMaxSamples));
        stride = std::max(stride, 2);
        int gridW = std::min(kMaxSampleGridX, (width - 2 + stride - 1) / stride);
        int gridH = std::min(kMaxSampleGridY, (height - 2 + stride - 1) / stride);
        int totalSamples = gridW * gridH;

        if (totalSamples >= 32)
        {
            dim3 sBlock(16, 16, 1);
            dim3 sGrid((gridW + 15) / 16, (gridH + 15) / 16, 1);
            ExtractNoiseSamplesKernel<<<sGrid, sBlock, 0, stream>>>(
                width, height, stride, gridW, gridH, params.inputSpace, src4, ws->d_samples);

            cudaMemcpyAsync(ws->h_samples.data(), ws->d_samples,
                            totalSamples * sizeof(GpuNoiseSample), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);

            std::vector<dn::NoiseSample> chanSamples[3];
            for (int c = 0; c < 3; ++c) chanSamples[c].reserve(totalSamples);
            for (int i = 0; i < totalSamples; ++i)
            {
                const GpuNoiseSample& gs = ws->h_samples[i];
                for (int c = 0; c < 3; ++c)
                {
                    if (gs.valid[c])
                        chanSamples[c].push_back({ gs.mean[c], gs.absHH[c] });
                }
            }
            const bool uniformOnly = (params.inputSpace == kSpaceUniformNoVST);
            for (int c = 0; c < 3; ++c)
            {
                dn::FitPoissonGaussianChannel(chanSamples[c], uniformOnly, rawA[c], rawB[c]);
            }
        }
    }

    dn::ChannelProfile3 prof = dn::FinalizeProfile(rawA, rawB, params);
    const float mix = dn::ClampF(params.mix, 0.0f, 1.0f);

    if (!isNLM)
    {
        const int useY0U0V0 = (params.mode == kModeWaveletsY0U0V0) ? 1 : 0;
        PreprocessVSTKernel<<<grid, block, 0, stream>>>(
            width, height, params.inputSpace, useY0U0V0, prof, src4, ws->d_bufA);

        float4* curr = ws->d_bufA;
        float4* next = ws->d_bufB;
        float4* tmp  = ws->d_bufC;
        float4* det  = ws->d_bufD;
        float4* acc  = ws->d_bufE;

        const int scales = std::max(1, std::min(6, params.waveletScales));
        for (int s = 0; s < scales; ++s)
        {
            int step = 1 << s;
            ATrousHorizKernel<<<grid, block, 0, stream>>>(width, height, step, curr, tmp);
            ATrousVertAndDetailKernel<<<grid, block, 0, stream>>>(width, height, step, curr, tmp, next, det);

            float baseSig = dn::WaveletBandSigma(s) *
                            dn::ScaleBandMultiplier(s, params.fineScale, params.mediumScale, params.coarseScale);
            float sig0 = baseSig * params.lumaStrength;
            float sig1 = baseSig * (useY0U0V0 ? params.chromaStrength : params.lumaStrength);
            float sig2 = baseSig * (useY0U0V0 ? params.chromaStrength : params.lumaStrength);

            WaveletShrinkAccumKernel<<<grid, block, 0, stream>>>(
                width, height, useY0U0V0, (s == 0) ? 1 : 0, sig0, sig1, sig2, det, acc);

            std::swap(curr, next);
        }

        WaveletReconstructPostKernel<<<grid, block, 0, stream>>>(
            width, height, useY0U0V0, params.inputSpace, params.viewMode, mix,
            prof, curr, acc, src4, dst4);
    }
    else
    {
        PreprocessVSTKernel<<<grid, block, 0, stream>>>(
            width, height, params.inputSpace, 0, prof, src4, ws->d_bufA);

        const int P = std::max(1, std::min(4, params.patchRadius));
        const int K = std::max(1, std::min(9, params.searchRadius));
        const float scatter = std::max(0.0f, params.scattering);
        const float h2 = 3.0f * 0.45f * 0.45f * 2.0f;
        const float invH2 = 1.0f / std::max(h2, 1e-4f);
        const float wCenter = std::max(0.02f, dn::ClampF(params.centralWeight, 0.0f, 1.0f));

        NLMInitAccumKernel<<<grid, block, 0, stream>>>(
            width, height, wCenter, ws->d_bufA, ws->d_bufE);

        for (int dy = 0; dy <= K; ++dy)
        {
            int dxStart = (dy == 0) ? 1 : -K;
            for (int dx = dxStart; dx <= K; ++dx)
            {
                float scaleX = 1.0f + scatter * (fabsf(static_cast<float>(dx)) / static_cast<float>(K));
                float scaleY = 1.0f + scatter * (fabsf(static_cast<float>(dy)) / static_cast<float>(K));
                int sdx = static_cast<int>(std::lround(dx * scaleX));
                int sdy = static_cast<int>(std::lround(dy * scaleY));
                if (sdx == 0 && sdy == 0) continue;

                NLMSqDiffKernel<<<grid, block, 0, stream>>>(
                    width, height, sdx, sdy, ws->d_bufA, ws->d_scalarA);
                BoxHorizKernel<<<grid, block, 0, stream>>>(
                    width, height, P, ws->d_scalarA, ws->d_scalarB);
                BoxVertKernel<<<grid, block, 0, stream>>>(
                    width, height, P, ws->d_scalarB, ws->d_scalarC);
                NLMAccumSymmetricKernel<<<grid, block, 0, stream>>>(
                    width, height, sdx, sdy, invH2, ws->d_bufA, ws->d_scalarC, ws->d_bufE);
            }
        }

        const float lumaBlend   = dn::ClampF(params.lumaStrength, 0.0f, 1.0f);
        const float chromaBlend = dn::ClampF(params.chromaStrength, 0.0f, 1.0f);

        NLMPostprocessKernel<<<grid, block, 0, stream>>>(
            width, height, params.inputSpace, params.viewMode,
            lumaBlend, chromaBlend, mix, prof, ws->d_bufA, ws->d_bufE, src4, dst4);
    }
}
