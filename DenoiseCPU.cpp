#include "DenoiseCommon.h"
#include "DenoiseMath.h"

#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <functional>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>

namespace
{

struct Float3
{
    float r, g, b;
};

// Immortal persistent worker thread pool: eliminates hundreds of OS pthread_create/join
// calls per frame across Wavelet scales and Non-Local Means shifts!
class PersistentThreadPool
{
public:
    static PersistentThreadPool& instance()
    {
        // Immortal singleton avoids static-destructor teardown hangs on host exit
        static PersistentThreadPool* s_pool = new PersistentThreadPool();
        return *s_pool;
    }

    void parallelForY(int height, const std::function<void(int, int)>& fn)
    {
        if (numWorkers_ == 0 || height < 64)
        {
            fn(0, height);
            return;
        }
        // Non-blocking lock: if another host render thread is already using the pool, run inline safely
        std::unique_lock<std::mutex> runLock(runMtx_, std::try_to_lock);
        if (!runLock.owns_lock())
        {
            fn(0, height);
            return;
        }

        const int totalThreads = numWorkers_ + 1; // workers + caller thread
        const int rowsPerThread = (height + totalThreads - 1) / totalThreads;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            curFn_ = &fn;
            curHeight_ = height;
            curRowsPerThread_ = rowsPerThread;
            remaining_.store(numWorkers_, std::memory_order_relaxed);
            ++gen_;
        }
        cvStart_.notify_all();

        // Caller thread executes slice 0 immediately (zero wasted wake latency!)
        int y0 = 0;
        int y1 = std::min(height, rowsPerThread);
        if (y0 < y1) fn(y0, y1);

        // Wait for worker slices 1..numWorkers_
        if (remaining_.load(std::memory_order_acquire) > 0)
        {
            std::unique_lock<std::mutex> lk(doneMtx_);
            cvDone_.wait(lk, [&]() { return remaining_.load(std::memory_order_acquire) == 0; });
        }
    }

private:
    PersistentThreadPool()
    {
        unsigned int hw = std::thread::hardware_concurrency();
        unsigned int total = std::min<unsigned int>(std::max<unsigned int>(hw, 1u), 16u);
        numWorkers_ = (total > 1u) ? static_cast<int>(total - 1u) : 0;
        for (int w = 0; w < numWorkers_; ++w)
        {
            const int sliceIdx = w + 1;
            std::thread([this, sliceIdx]() { workerLoop(sliceIdx); }).detach();
        }
    }

    void workerLoop(int sliceIdx)
    {
        uint64_t myGen = 0;
        for (;;)
        {
            const std::function<void(int, int)>* fn = nullptr;
            int h = 0, rpt = 0;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cvStart_.wait(lk, [&]() { return gen_ != myGen; });
                myGen = gen_;
                fn = curFn_;
                h = curHeight_;
                rpt = curRowsPerThread_;
            }
            int y0 = sliceIdx * rpt;
            int y1 = std::min(h, y0 + rpt);
            if (fn && y0 < y1) (*fn)(y0, y1);

            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1)
            {
                std::lock_guard<std::mutex> lk(doneMtx_);
                cvDone_.notify_one();
            }
        }
    }

    int numWorkers_ = 0;
    std::mutex runMtx_;
    std::mutex mtx_;
    std::condition_variable cvStart_;
    std::mutex doneMtx_;
    std::condition_variable cvDone_;
    std::atomic<int> remaining_{0};
    uint64_t gen_ = 0;
    const std::function<void(int, int)>* curFn_ = nullptr;
    int curHeight_ = 0;
    int curRowsPerThread_ = 0;
};

static inline void ParallelForY(int height, const std::function<void(int, int)>& fn)
{
    PersistentThreadPool::instance().parallelForY(height, fn);
}

static dn::ChannelProfile3 EstimateOrManualProfileCPU(
    int width,
    int height,
    int srcRowFloats,
    const float* srcRGBA,
    const DenoiseParams& params)
{
    float rawA[3] = { params.poissonA, params.poissonA, params.poissonA };
    float rawB[3] = { params.gaussianB, params.gaussianB, params.gaussianB };

    if (params.profileMode == kProfileAuto && width >= 8 && height >= 8)
    {
        const int targetSamples = 12288;
        int stride = static_cast<int>(std::sqrt(static_cast<double>(width * height) / targetSamples));
        stride = std::max(stride, 2);

        std::vector<dn::NoiseSample> samples[3];
        for (int c = 0; c < 3; ++c) samples[c].reserve(targetSamples + 256);

        const float hiClip = (params.inputSpace == kSpaceLinear) ? 8.0f : 0.98f;
        const float loClip = -0.05f;

        for (int y = 0; y < height - 2; y += stride)
        {
            const float* row0 = srcRGBA + static_cast<std::ptrdiff_t>(y) * srcRowFloats;
            const float* row2 = srcRGBA + static_cast<std::ptrdiff_t>(y + 2) * srcRowFloats;
            for (int x = 0; x < width - 2; x += stride)
            {
                const float* p00 = row0 + x * 4;
                const float* p02 = row0 + (x + 2) * 4;
                const float* p20 = row2 + x * 4;
                const float* p22 = row2 + (x + 2) * 4;

                for (int c = 0; c < 3; ++c)
                {
                    float v00 = p00[c], v02 = p02[c], v20 = p20[c], v22 = p22[c];
                    if (!std::isfinite(v00) || !std::isfinite(v02) || !std::isfinite(v20) || !std::isfinite(v22))
                        continue;
                    if (params.inputSpace != kSpaceLinear && params.inputSpace != kSpaceUniformNoVST)
                    {
                        if (v00 >= hiClip || v02 >= hiClip || v20 >= hiClip || v22 >= hiClip ||
                            v00 <= loClip || v02 <= loClip || v20 <= loClip || v22 <= loClip)
                            continue;
                    }
                    float l00 = dn::ToLinear(v00, params.inputSpace);
                    float l02 = dn::ToLinear(v02, params.inputSpace);
                    float l20 = dn::ToLinear(v20, params.inputSpace);
                    float l22 = dn::ToLinear(v22, params.inputSpace);

                    float m  = 0.25f * (l00 + l02 + l20 + l22);
                    float hh = 0.5f * fabsf(l00 - l02 - l20 + l22);
                    samples[c].push_back({ m, hh });
                }
            }
        }

        const bool uniformOnly = (params.inputSpace == kSpaceUniformNoVST);
        for (int c = 0; c < 3; ++c)
        {
            dn::FitPoissonGaussianChannel(samples[c], uniformOnly, rawA[c], rawB[c]);
        }
    }

    return dn::FinalizeProfile(rawA, rawB, params);
}

// Separable B3-spline [1, 4, 6, 4, 1] / 16 with stride = step
static void ATrousBlurCPU(
    int width,
    int height,
    int step,
    const std::vector<Float3>& in,
    std::vector<Float3>& tmp,
    std::vector<Float3>& out)
{
    // Horizontal pass
    ParallelForY(height, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y)
        {
            const Float3* rowIn = &in[static_cast<size_t>(y) * width];
            Float3* rowTmp = &tmp[static_cast<size_t>(y) * width];
            for (int x = 0; x < width; ++x)
            {
                int xm2 = dn::MirrorIndex(x - 2 * step, width);
                int xm1 = dn::MirrorIndex(x - step,     width);
                int xp1 = dn::MirrorIndex(x + step,     width);
                int xp2 = dn::MirrorIndex(x + 2 * step, width);

                const Float3& a = rowIn[xm2];
                const Float3& b = rowIn[xm1];
                const Float3& c = rowIn[x];
                const Float3& d = rowIn[xp1];
                const Float3& e = rowIn[xp2];

                rowTmp[x] = {
                    (a.r + 4.0f * b.r + 6.0f * c.r + 4.0f * d.r + e.r) * 0.0625f,
                    (a.g + 4.0f * b.g + 6.0f * c.g + 4.0f * d.g + e.g) * 0.0625f,
                    (a.b + 4.0f * b.b + 6.0f * c.b + 4.0f * d.b + e.b) * 0.0625f
                };
            }
        }
    });

    // Vertical pass
    ParallelForY(height, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y)
        {
            int ym2 = dn::MirrorIndex(y - 2 * step, height);
            int ym1 = dn::MirrorIndex(y - step,     height);
            int yp1 = dn::MirrorIndex(y + step,     height);
            int yp2 = dn::MirrorIndex(y + 2 * step, height);

            const Float3* r0 = &tmp[static_cast<size_t>(ym2) * width];
            const Float3* r1 = &tmp[static_cast<size_t>(ym1) * width];
            const Float3* r2 = &tmp[static_cast<size_t>(y)   * width];
            const Float3* r3 = &tmp[static_cast<size_t>(yp1) * width];
            const Float3* r4 = &tmp[static_cast<size_t>(yp2) * width];
            Float3* rowOut   = &out[static_cast<size_t>(y)   * width];

            for (int x = 0; x < width; ++x)
            {
                rowOut[x] = {
                    (r0[x].r + 4.0f * r1[x].r + 6.0f * r2[x].r + 4.0f * r3[x].r + r4[x].r) * 0.0625f,
                    (r0[x].g + 4.0f * r1[x].g + 6.0f * r2[x].g + 4.0f * r3[x].g + r4[x].g) * 0.0625f,
                    (r0[x].b + 4.0f * r1[x].b + 6.0f * r2[x].b + 4.0f * r3[x].b + r4[x].b) * 0.0625f
                };
            }
        }
    });
}

static inline float BayesShrinkScalar(float d, float localEnergy, float sigmaN)
{
    if (sigmaN <= 1e-7f) return d;
    float varN = sigmaN * sigmaN;
    float sigVar = std::max(localEnergy - varN, 0.0f);
    float sigStd = sqrtf(sigVar);
    float th = (sigStd > 1e-6f) ? std::min(varN / sigStd, 3.5f * sigmaN) : (3.5f * sigmaN);
    float ad = fabsf(d);
    if (ad <= th) return 0.0f;
    return (d > 0.0f ? 1.0f : -1.0f) * (ad - th);
}

static void RunWaveletsCPU(
    int width,
    int height,
    std::vector<Float3>& vst,
    const DenoiseParams& params)
{
    const size_t nPix = static_cast<size_t>(width) * height;
    const bool useY0U0V0 = (params.mode == kModeWaveletsY0U0V0);

    if (useY0U0V0)
    {
        ParallelForY(height, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y)
            {
                Float3* row = &vst[static_cast<size_t>(y) * width];
                for (int x = 0; x < width; ++x)
                {
                    float yv, uv, vv;
                    dn::RGBToY0U0V0(row[x].r, row[x].g, row[x].b, yv, uv, vv);
                    row[x] = { yv, uv, vv };
                }
            }
        });
    }

    const int scales = std::max(1, std::min(6, params.waveletScales));
    std::vector<Float3> curr = vst;
    std::vector<Float3> next(nPix);
    std::vector<Float3> tmp(nPix);
    std::vector<Float3> detail(nPix);
    std::vector<Float3> accum(nPix, { 0.0f, 0.0f, 0.0f });

    for (int s = 0; s < scales; ++s)
    {
        int step = 1 << s;
        ATrousBlurCPU(width, height, step, curr, tmp, next);

        // Compute detail = curr - next
        ParallelForY(height, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y)
            {
                size_t off = static_cast<size_t>(y) * width;
                for (int x = 0; x < width; ++x)
                {
                    size_t idx = off + x;
                    detail[idx] = {
                        curr[idx].r - next[idx].r,
                        curr[idx].g - next[idx].g,
                        curr[idx].b - next[idx].b
                    };
                }
            }
        });

        const float baseSig = dn::WaveletBandSigma(s) *
                              dn::ScaleBandMultiplier(s, params.fineScale, params.mediumScale, params.coarseScale);
        const float sig0 = baseSig * (useY0U0V0 ? params.lumaStrength : params.lumaStrength);
        const float sig1 = baseSig * (useY0U0V0 ? params.chromaStrength : params.lumaStrength);
        const float sig2 = baseSig * (useY0U0V0 ? params.chromaStrength : params.lumaStrength);

        // BayesShrink with 3x3 local variance estimation + joint chroma shrinkage in Y0U0V0
        ParallelForY(height, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y)
            {
                int ym = dn::MirrorIndex(y - 1, height);
                int yp = dn::MirrorIndex(y + 1, height);
                const Float3* rM = &detail[static_cast<size_t>(ym) * width];
                const Float3* r0 = &detail[static_cast<size_t>(y)  * width];
                const Float3* rP = &detail[static_cast<size_t>(yp) * width];
                Float3* accRow = &accum[static_cast<size_t>(y) * width];

                for (int x = 0; x < width; ++x)
                {
                    int xm = dn::MirrorIndex(x - 1, width);
                    int xp = dn::MirrorIndex(x + 1, width);

                    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f;
                    const Float3* rows[3] = { rM, r0, rP };
                    int xs[3] = { xm, x, xp };
                    for (int ry = 0; ry < 3; ++ry)
                    {
                        for (int rx = 0; rx < 3; ++rx)
                        {
                            const Float3& p = rows[ry][xs[rx]];
                            e0 += p.r * p.r;
                            e1 += p.g * p.g;
                            e2 += p.b * p.b;
                        }
                    }
                    e0 *= (1.0f / 9.0f);
                    e1 *= (1.0f / 9.0f);
                    e2 *= (1.0f / 9.0f);

                    const Float3& d = r0[x];
                    float o0 = BayesShrinkScalar(d.r, e0, sig0);
                    float o1, o2;
                    if (useY0U0V0)
                    {
                        // Joint vector chroma shrinkage to avoid hue shifts
                        float sigmaC = sig1;
                        if (sigmaC <= 1e-7f)
                        {
                            o1 = d.g;
                            o2 = d.b;
                        }
                        else
                        {
                            float varC = 2.0f * sigmaC * sigmaC;
                            float eC = e1 + e2;
                            float sigVar = std::max(eC - varC, 0.0f);
                            float sigStd = sqrtf(0.5f * sigVar);
                            float th = (sigStd > 1e-6f)
                                ? std::min((sigmaC * sigmaC) / sigStd, 3.5f * sigmaC)
                                : (3.5f * sigmaC);
                            float mag = sqrtf(d.g * d.g + d.b * d.b);
                            float scale = (mag > th && mag > 1e-12f) ? ((mag - th) / mag) : 0.0f;
                            o1 = d.g * scale;
                            o2 = d.b * scale;
                        }
                    }
                    else
                    {
                        o1 = BayesShrinkScalar(d.g, e1, sig1);
                        o2 = BayesShrinkScalar(d.b, e2, sig2);
                    }

                    accRow[x].r += o0;
                    accRow[x].g += o1;
                    accRow[x].b += o2;
                }
            }
        });

        curr.swap(next);
    }

    // Reconstruct: residual (curr) + accumulated shrunken details
    ParallelForY(height, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y)
        {
            size_t off = static_cast<size_t>(y) * width;
            for (int x = 0; x < width; ++x)
            {
                size_t idx = off + x;
                float c0 = curr[idx].r + accum[idx].r;
                float c1 = curr[idx].g + accum[idx].g;
                float c2 = curr[idx].b + accum[idx].b;
                if (useY0U0V0)
                {
                    float r, g, b;
                    dn::Y0U0V0ToRGB(c0, c1, c2, r, g, b);
                    vst[idx] = { r, g, b };
                }
                else
                {
                    vst[idx] = { c0, c1, c2 };
                }
            }
        }
    });
}

// Separable box filter on scalar float buffer (radius P)
static void BoxFilterScalarCPU(
    int width,
    int height,
    int P,
    const std::vector<float>& in,
    std::vector<float>& tmp,
    std::vector<float>& out)
{
    const float invLen = 1.0f / static_cast<float>(2 * P + 1);

    ParallelForY(height, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y)
        {
            const float* rowIn = &in[static_cast<size_t>(y) * width];
            float* rowTmp = &tmp[static_cast<size_t>(y) * width];
            float sum = 0.0f;
            for (int k = -P; k <= P; ++k) sum += rowIn[dn::MirrorIndex(k, width)];
            rowTmp[0] = sum * invLen;
            for (int x = 1; x < width; ++x)
            {
                sum += rowIn[dn::MirrorIndex(x + P, width)] - rowIn[dn::MirrorIndex(x - P - 1, width)];
                rowTmp[x] = sum * invLen;
            }
        }
    });

    ParallelForY(height, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y)
        {
            float* rowOut = &out[static_cast<size_t>(y) * width];
            std::fill(rowOut, rowOut + width, 0.0f);
            for (int ky = -P; ky <= P; ++ky)
            {
                const float* rowT = &tmp[static_cast<size_t>(dn::MirrorIndex(y + ky, height)) * width];
                for (int x = 0; x < width; ++x) rowOut[x] += rowT[x];
            }
            for (int x = 0; x < width; ++x) rowOut[x] *= invLen;
        }
    });
}

static void RunNonLocalMeansCPU(
    int width,
    int height,
    std::vector<Float3>& vst,
    const DenoiseParams& params)
{
    const size_t nPix = static_cast<size_t>(width) * height;
    const int P = std::max(1, std::min(4, params.patchRadius));
    const int K = std::max(1, std::min(9, params.searchRadius));
    const float scatter = std::max(0.0f, params.scattering);

    // Filtering parameter h^2 for 3-channel unit-variance VST space
    const float h2 = 3.0f * 0.45f * 0.45f * 2.0f; // calibrated for unbiased (D - 6)
    const float invH2 = 1.0f / std::max(h2, 1e-4f);
    const float wCenter = std::max(0.02f, dn::ClampF(params.centralWeight, 0.0f, 1.0f));

    std::vector<Float3> acc(nPix);
    std::vector<float> wSum(nPix, wCenter);
    for (size_t i = 0; i < nPix; ++i)
    {
        acc[i] = { vst[i].r * wCenter, vst[i].g * wCenter, vst[i].b * wCenter };
    }

    std::vector<float> diff(nPix);
    std::vector<float> tmp(nPix);
    std::vector<float> dist(nPix);

    // Loop over upper half-plane offsets (dy > 0) or (dy == 0 && dx > 0)
    for (int dy = 0; dy <= K; ++dy)
    {
        int dxStart = (dy == 0) ? 1 : -K;
        for (int dx = dxStart; dx <= K; ++dx)
        {
            // Scattering expands offset spacing for coarse low-frequency noise
            float scaleX = 1.0f + scatter * (fabsf(static_cast<float>(dx)) / static_cast<float>(K));
            float scaleY = 1.0f + scatter * (fabsf(static_cast<float>(dy)) / static_cast<float>(K));
            int sdx = static_cast<int>(std::lround(dx * scaleX));
            int sdy = static_cast<int>(std::lround(dy * scaleY));
            if (sdx == 0 && sdy == 0) continue;

            // 1. Squared difference S(x,y) = ||I(x,y) - I(x+sdx, y+sdy)||^2
            ParallelForY(height, [&](int y0, int y1) {
                for (int y = y0; y < y1; ++y)
                {
                    int y2 = dn::MirrorIndex(y + sdy, height);
                    const Float3* r1 = &vst[static_cast<size_t>(y)  * width];
                    const Float3* r2 = &vst[static_cast<size_t>(y2) * width];
                    float* dRow = &diff[static_cast<size_t>(y) * width];
                    for (int x = 0; x < width; ++x)
                    {
                        int x2 = dn::MirrorIndex(x + sdx, width);
                        float dr = r1[x].r - r2[x2].r;
                        float dg = r1[x].g - r2[x2].g;
                        float db = r1[x].b - r2[x2].b;
                        dRow[x] = dr * dr + dg * dg + db * db;
                    }
                }
            });

            // 2. Patch mean distance via separable box filter of radius P
            BoxFilterScalarCPU(width, height, P, diff, tmp, dist);

            // 3. Accumulate both (+sdx, +sdy) and (-sdx, -sdy) race-free
            ParallelForY(height, [&](int y0, int y1) {
                for (int y = y0; y < y1; ++y)
                {
                    int yp = dn::MirrorIndex(y + sdy, height);
                    int ym = dn::MirrorIndex(y - sdy, height);
                    const Float3* rowP = &vst[static_cast<size_t>(yp) * width];
                    const Float3* rowM = &vst[static_cast<size_t>(ym) * width];
                    const float* dCur  = &dist[static_cast<size_t>(y)  * width];
                    const float* dM    = &dist[static_cast<size_t>(ym) * width];
                    Float3* accRow     = &acc[static_cast<size_t>(y) * width];
                    float* wRow        = &wSum[static_cast<size_t>(y) * width];

                    for (int x = 0; x < width; ++x)
                    {
                        int xp = dn::MirrorIndex(x + sdx, width);
                        int xm = dn::MirrorIndex(x - sdx, width);

                        float dp = std::max(dCur[x] - 6.0f, 0.0f);
                        float wp = expf(-dp * invH2);

                        float dm = std::max(dM[xm] - 6.0f, 0.0f);
                        float wm = expf(-dm * invH2);

                        accRow[x].r += wp * rowP[xp].r + wm * rowM[xm].r;
                        accRow[x].g += wp * rowP[xp].g + wm * rowM[xm].g;
                        accRow[x].b += wp * rowP[xp].b + wm * rowM[xm].b;
                        wRow[x]     += wp + wm;
                    }
                }
            });
        }
    }

    // Normalize and apply Luma/Chroma selective blend in Y0U0V0 space
    const float lumaBlend   = dn::ClampF(params.lumaStrength, 0.0f, 1.0f);
    const float chromaBlend = dn::ClampF(params.chromaStrength, 0.0f, 1.0f);

    ParallelForY(height, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y)
        {
            size_t off = static_cast<size_t>(y) * width;
            for (int x = 0; x < width; ++x)
            {
                size_t idx = off + x;
                float invW = 1.0f / std::max(wSum[idx], 1e-8f);
                Float3 den = { acc[idx].r * invW, acc[idx].g * invW, acc[idx].b * invW };

                if (lumaBlend < 0.999f || chromaBlend < 0.999f)
                {
                    float oy, ou, ov, dy, du, dv;
                    dn::RGBToY0U0V0(vst[idx].r, vst[idx].g, vst[idx].b, oy, ou, ov);
                    dn::RGBToY0U0V0(den.r, den.g, den.b, dy, du, dv);
                    float fy = oy + lumaBlend * (dy - oy);
                    float fu = ou + chromaBlend * (du - ou);
                    float fv = ov + chromaBlend * (dv - ov);
                    dn::Y0U0V0ToRGB(fy, fu, fv, den.r, den.g, den.b);
                }
                vst[idx] = den;
            }
        }
    });
}

} // namespace

void RunDenoiseCPU(
    int width,
    int height,
    int srcRowBytes,
    int dstRowBytes,
    const float* srcRGBA,
    float* dstRGBA,
    const DenoiseParams& params)
{
    if (width <= 0 || height <= 0 || !srcRGBA || !dstRGBA) return;

    const int srcRowFloats = srcRowBytes / static_cast<int>(sizeof(float));
    const int dstRowFloats = dstRowBytes / static_cast<int>(sizeof(float));

    if (params.viewMode == kViewOriginal || params.mix <= 1e-6f || params.strength <= 1e-6f)
    {
        ParallelForY(height, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y)
            {
                std::memcpy(
                    dstRGBA + static_cast<std::ptrdiff_t>(y) * dstRowFloats,
                    srcRGBA + static_cast<std::ptrdiff_t>(y) * srcRowFloats,
                    static_cast<size_t>(width) * 4 * sizeof(float));
            }
        });
        return;
    }

    dn::ChannelProfile3 prof = EstimateOrManualProfileCPU(width, height, srcRowFloats, srcRGBA, params);

    const size_t nPix = static_cast<size_t>(width) * height;
    std::vector<Float3> vst(nPix);

    // 1. Input transfer -> Linear -> Forward VST
    ParallelForY(height, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y)
        {
            const float* srcRow = srcRGBA + static_cast<std::ptrdiff_t>(y) * srcRowFloats;
            Float3* vstRow = &vst[static_cast<size_t>(y) * width];
            for (int x = 0; x < width; ++x)
            {
                float r = dn::ToLinear(srcRow[x * 4 + 0], params.inputSpace);
                float g = dn::ToLinear(srcRow[x * 4 + 1], params.inputSpace);
                float b = dn::ToLinear(srcRow[x * 4 + 2], params.inputSpace);
                vstRow[x] = {
                    dn::ForwardVST(r, 0, prof),
                    dn::ForwardVST(g, 1, prof),
                    dn::ForwardVST(b, 2, prof)
                };
            }
        }
    });

    // 2. Denoise in variance-stabilized space
    if (params.mode == kModeNonLocalMeans)
    {
        RunNonLocalMeansCPU(width, height, vst, params);
    }
    else
    {
        RunWaveletsCPU(width, height, vst, params);
    }

    // 3. Inverse VST -> Output transfer -> Mix / ViewMode
    const float mix = dn::ClampF(params.mix, 0.0f, 1.0f);
    ParallelForY(height, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y)
        {
            const float* srcRow = srcRGBA + static_cast<std::ptrdiff_t>(y) * srcRowFloats;
            float* dstRow       = dstRGBA + static_cast<std::ptrdiff_t>(y) * dstRowFloats;
            const Float3* vstRow = &vst[static_cast<size_t>(y) * width];

            for (int x = 0; x < width; ++x)
            {
                float sr = srcRow[x * 4 + 0];
                float sg = srcRow[x * 4 + 1];
                float sb = srcRow[x * 4 + 2];
                float sa = srcRow[x * 4 + 3];

                float dr = dn::FromLinear(dn::InverseVST(vstRow[x].r, 0, prof), params.inputSpace);
                float dg = dn::FromLinear(dn::InverseVST(vstRow[x].g, 1, prof), params.inputSpace);
                float db = dn::FromLinear(dn::InverseVST(vstRow[x].b, 2, prof), params.inputSpace);

                if (!std::isfinite(dr)) dr = sr;
                if (!std::isfinite(dg)) dg = sg;
                if (!std::isfinite(db)) db = sb;

                float outR = sr + mix * (dr - sr);
                float outG = sg + mix * (dg - sg);
                float outB = sb + mix * (db - sb);

                if (params.viewMode == kViewNoise)
                {
                    outR = 0.5f + 5.0f * (sr - outR);
                    outG = 0.5f + 5.0f * (sg - outG);
                    outB = 0.5f + 5.0f * (sb - outB);
                }

                dstRow[x * 4 + 0] = outR;
                dstRow[x * 4 + 1] = outG;
                dstRow[x * 4 + 2] = outB;
                dstRow[x * 4 + 3] = sa;
            }
        }
    });
}
