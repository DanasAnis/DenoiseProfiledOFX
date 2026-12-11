#include "DenoiseProfiledPlugin.h"
#include "DenoiseCommon.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "ofxsImageEffect.h"
#include "ofxsMultiThread.h"
#include "ofxsProcessing.h"
#include "ofxsLog.h"

#define kPluginName        "Denoise (Profiled)"
#define kPluginGrouping    "Darktable"
#define kPluginDescription "Poisson-Gaussian Variance-Stabilized Denoiser (Wavelets Y0U0V0/RGB & Non-Local Means), modeled after darktable denoise (profiled)."
#define kPluginIdentifier  "com.Dan.DarktableDenoiseProfiled"
#define kPluginVersionMajor 1
#define kPluginVersionMinor 0

#define kSupportsTiles             false
#define kSupportsMultiResolution   false
#define kSupportsMultipleClipPARs  false

// Parameter names
static const char* kParamMode           = "mode";
static const char* kParamInputSpace     = "inputSpace";
static const char* kParamProfileMode    = "profileMode";
static const char* kParamStrength       = "strength";
static const char* kParamPoissonA       = "poissonA";
static const char* kParamGaussianB      = "gaussianB";
static const char* kParamShadowsBias    = "shadowsBias";

static const char* kParamLumaStrength   = "lumaStrength";
static const char* kParamChromaStrength = "chromaStrength";

static const char* kParamGroupWavelets  = "groupWavelets";
static const char* kParamWaveletScales  = "waveletScales";
static const char* kParamFineScale      = "fineScale";
static const char* kParamMediumScale    = "mediumScale";
static const char* kParamCoarseScale    = "coarseScale";

static const char* kParamGroupNLM       = "groupNLM";
static const char* kParamPatchRadius    = "patchRadius";
static const char* kParamSearchRadius   = "searchRadius";
static const char* kParamScattering     = "scattering";
static const char* kParamCentralWeight  = "centralWeight";

static const char* kParamMix            = "mix";
static const char* kParamViewMode       = "viewMode";

////////////////////////////////////////////////////////////////////////////////

class DenoiseProcessor : public OFX::ImageProcessor
{
public:
    explicit DenoiseProcessor(OFX::ImageEffect& p_Instance, CudaWorkspace* p_CudaWs)
        : OFX::ImageProcessor(p_Instance)
        , _srcImg(nullptr)
        , _cudaWs(p_CudaWs)
        , _params{}
    {
    }

    void setSrcImg(OFX::Image* p_SrcImg) { _srcImg = p_SrcImg; }
    void setParams(const DenoiseParams& p_Params) { _params = p_Params; }

    virtual void processImagesCUDA()
    {
        const OfxRectI& bounds = _srcImg->getBounds();
        const int width  = bounds.x2 - bounds.x1;
        const int height = bounds.y2 - bounds.y1;

        const float* input = static_cast<const float*>(_srcImg->getPixelData());
        float* output      = static_cast<float*>(_dstImg->getPixelData());

        RunDenoiseCUDA(_pCudaStream, _cudaWs, width, height, input, output, _params);
    }

    // Override process() for CPU fallback so full-frame spatial denoiser runs once
    // (using internal multi-threading in RunDenoiseCPU) instead of row-slicing the full algorithm.
    virtual void multiThreadProcessImages(OfxRectI /*p_ProcWindow*/)
    {
        // Unused: CPU path is invoked once in processFullFrameCPU()
    }

    void processFullFrameHost()
    {
        const OfxRectI& srcBounds = _srcImg->getBounds();
        const OfxRectI& dstBounds = _dstImg->getBounds();
        const int width  = std::min(srcBounds.x2 - srcBounds.x1, dstBounds.x2 - dstBounds.x1);
        const int height = std::min(srcBounds.y2 - srcBounds.y1, dstBounds.y2 - dstBounds.y1);
        if (width <= 0 || height <= 0) return;

        const OFX::BitDepthEnum depth = _dstImg->getPixelDepth();
        const int srcRowBytes = _srcImg->getRowBytes();
        const int dstRowBytes = _dstImg->getRowBytes();
        const char* srcBase = static_cast<const char*>(_srcImg->getPixelAddress(srcBounds.x1, srcBounds.y1));
        char* dstBase       = static_cast<char*>(_dstImg->getPixelAddress(dstBounds.x1, dstBounds.y1));

        if (depth == OFX::eBitDepthFloat)
        {
            RunDenoiseCPU(
                width,
                height,
                srcRowBytes,
                dstRowBytes,
                reinterpret_cast<const float*>(srcBase),
                reinterpret_cast<float*>(dstBase),
                _params);
            return;
        }

        // Convert 8-bit or 16-bit host buffers to float, denoise on CPU, and convert back
        const size_t nPix = static_cast<size_t>(width) * height;
        std::vector<float> tmpSrc(nPix * 4);
        std::vector<float> tmpDst(nPix * 4);

        for (int y = 0; y < height; ++y)
        {
            const char* sRow = srcBase + static_cast<std::ptrdiff_t>(y) * srcRowBytes;
            float* dRow = tmpSrc.data() + static_cast<size_t>(y) * width * 4;
            if (depth == OFX::eBitDepthUShort)
            {
                const uint16_t* s16 = reinterpret_cast<const uint16_t*>(sRow);
                constexpr float kInv16 = 1.0f / 65535.0f;
                for (int i = 0; i < width * 4; ++i) dRow[i] = s16[i] * kInv16;
            }
            else if (depth == OFX::eBitDepthUByte)
            {
                const uint8_t* s8 = reinterpret_cast<const uint8_t*>(sRow);
                constexpr float kInv8 = 1.0f / 255.0f;
                for (int i = 0; i < width * 4; ++i) dRow[i] = s8[i] * kInv8;
            }
        }

        RunDenoiseCPU(width, height, width * 16, width * 16, tmpSrc.data(), tmpDst.data(), _params);

        for (int y = 0; y < height; ++y)
        {
            const float* sRow = tmpDst.data() + static_cast<size_t>(y) * width * 4;
            char* dRow = dstBase + static_cast<std::ptrdiff_t>(y) * dstRowBytes;
            if (depth == OFX::eBitDepthUShort)
            {
                uint16_t* d16 = reinterpret_cast<uint16_t*>(dRow);
                for (int i = 0; i < width * 4; ++i)
                {
                    float v = std::max(0.0f, std::min(1.0f, sRow[i]));
                    d16[i] = static_cast<uint16_t>(std::lround(v * 65535.0f));
                }
            }
            else if (depth == OFX::eBitDepthUByte)
            {
                uint8_t* d8 = reinterpret_cast<uint8_t*>(dRow);
                for (int i = 0; i < width * 4; ++i)
                {
                    float v = std::max(0.0f, std::min(1.0f, sRow[i]));
                    d8[i] = static_cast<uint8_t>(std::lround(v * 255.0f));
                }
            }
        }
    }

    void run(bool isCudaEnabled)
    {
        if (isCudaEnabled)
        {
            process(); // Invokes zero-copy processImagesCUDA() in DaVinci Resolve
        }
        else
        {
            processFullFrameHost();
        }
    }

private:
    OFX::Image* _srcImg;
    CudaWorkspace* _cudaWs;
    DenoiseParams _params;
};

////////////////////////////////////////////////////////////////////////////////

class DenoiseProfiledPlugin : public OFX::ImageEffect
{
public:
    explicit DenoiseProfiledPlugin(OfxImageEffectHandle p_Handle);
    virtual ~DenoiseProfiledPlugin();

    virtual void render(const OFX::RenderArguments& p_Args);
    virtual bool isIdentity(const OFX::IsIdentityArguments& p_Args, OFX::Clip*& p_IdentityClip, double& p_IdentityTime);
    virtual void changedParam(const OFX::InstanceChangedArgs& p_Args, const std::string& p_ParamName);

private:
    DenoiseParams fetchParams(double time) const;
    void updateEnabledness();

    OFX::Clip* m_DstClip;
    OFX::Clip* m_SrcClip;

    OFX::ChoiceParam* m_Mode;
    OFX::ChoiceParam* m_InputSpace;
    OFX::ChoiceParam* m_ProfileMode;
    OFX::DoubleParam* m_Strength;
    OFX::DoubleParam* m_PoissonA;
    OFX::DoubleParam* m_GaussianB;
    OFX::DoubleParam* m_ShadowsBias;

    OFX::DoubleParam* m_LumaStrength;
    OFX::DoubleParam* m_ChromaStrength;

    OFX::IntParam*    m_WaveletScales;
    OFX::DoubleParam* m_FineScale;
    OFX::DoubleParam* m_MediumScale;
    OFX::DoubleParam* m_CoarseScale;

    OFX::IntParam*    m_PatchRadius;
    OFX::IntParam*    m_SearchRadius;
    OFX::DoubleParam* m_Scattering;
    OFX::DoubleParam* m_CentralWeight;

    OFX::DoubleParam* m_Mix;
    OFX::ChoiceParam* m_ViewMode;

    CudaWorkspace* m_CudaWs;
};

DenoiseProfiledPlugin::DenoiseProfiledPlugin(OfxImageEffectHandle p_Handle)
    : ImageEffect(p_Handle)
    , m_CudaWs(CreateCudaWorkspace())
{
    m_DstClip = fetchClip(kOfxImageEffectOutputClipName);
    m_SrcClip = fetchClip(kOfxImageEffectSimpleSourceClipName);

    m_Mode           = fetchChoiceParam(kParamMode);
    m_InputSpace     = fetchChoiceParam(kParamInputSpace);
    m_ProfileMode    = fetchChoiceParam(kParamProfileMode);
    m_Strength       = fetchDoubleParam(kParamStrength);
    m_PoissonA       = fetchDoubleParam(kParamPoissonA);
    m_GaussianB      = fetchDoubleParam(kParamGaussianB);
    m_ShadowsBias    = fetchDoubleParam(kParamShadowsBias);

    m_LumaStrength   = fetchDoubleParam(kParamLumaStrength);
    m_ChromaStrength = fetchDoubleParam(kParamChromaStrength);

    m_WaveletScales  = fetchIntParam(kParamWaveletScales);
    m_FineScale      = fetchDoubleParam(kParamFineScale);
    m_MediumScale    = fetchDoubleParam(kParamMediumScale);
    m_CoarseScale    = fetchDoubleParam(kParamCoarseScale);

    m_PatchRadius    = fetchIntParam(kParamPatchRadius);
    m_SearchRadius   = fetchIntParam(kParamSearchRadius);
    m_Scattering     = fetchDoubleParam(kParamScattering);
    m_CentralWeight  = fetchDoubleParam(kParamCentralWeight);

    m_Mix            = fetchDoubleParam(kParamMix);
    m_ViewMode       = fetchChoiceParam(kParamViewMode);

    updateEnabledness();
}

DenoiseProfiledPlugin::~DenoiseProfiledPlugin()
{
    DestroyCudaWorkspace(m_CudaWs);
    m_CudaWs = nullptr;
}

DenoiseParams DenoiseProfiledPlugin::fetchParams(double time) const
{
    DenoiseParams p{};
    m_Mode->getValueAtTime(time, p.mode);
    m_InputSpace->getValueAtTime(time, p.inputSpace);
    m_ProfileMode->getValueAtTime(time, p.profileMode);
    m_ViewMode->getValueAtTime(time, p.viewMode);

    p.strength       = static_cast<float>(m_Strength->getValueAtTime(time));
    // Scaled from user-friendly 1e-4 units into darktable's a/b units
    p.poissonA       = static_cast<float>(m_PoissonA->getValueAtTime(time)) * 1e-4f;
    p.gaussianB      = static_cast<float>(m_GaussianB->getValueAtTime(time)) * 1e-5f;
    p.shadowsBias    = static_cast<float>(m_ShadowsBias->getValueAtTime(time));

    p.lumaStrength   = static_cast<float>(m_LumaStrength->getValueAtTime(time));
    p.chromaStrength = static_cast<float>(m_ChromaStrength->getValueAtTime(time));

    p.waveletScales  = m_WaveletScales->getValueAtTime(time);
    p.fineScale      = static_cast<float>(m_FineScale->getValueAtTime(time));
    p.mediumScale    = static_cast<float>(m_MediumScale->getValueAtTime(time));
    p.coarseScale    = static_cast<float>(m_CoarseScale->getValueAtTime(time));

    p.patchRadius    = m_PatchRadius->getValueAtTime(time);
    p.searchRadius   = m_SearchRadius->getValueAtTime(time);
    p.scattering     = static_cast<float>(m_Scattering->getValueAtTime(time));
    p.centralWeight  = static_cast<float>(m_CentralWeight->getValueAtTime(time));

    p.mix            = static_cast<float>(m_Mix->getValueAtTime(time));
    return p;
}

void DenoiseProfiledPlugin::updateEnabledness()
{
    int mode = 0, profileMode = 0, inputSpace = 0;
    m_Mode->getValue(mode);
    m_ProfileMode->getValue(profileMode);
    m_InputSpace->getValue(inputSpace);

    const bool isManual   = (profileMode == kProfileManual);
    const bool isWavelets = (mode != kModeNonLocalMeans);
    const bool isY0U0V0   = (mode == kModeWaveletsY0U0V0 || mode == kModeNonLocalMeans);
    const bool useVST     = (inputSpace != kSpaceUniformNoVST);

    m_PoissonA->setEnabled(isManual && useVST);
    m_GaussianB->setEnabled(isManual);
    m_ShadowsBias->setEnabled(useVST);

    m_ChromaStrength->setEnabled(isY0U0V0);

    m_WaveletScales->setEnabled(isWavelets);
    m_FineScale->setEnabled(isWavelets);
    m_MediumScale->setEnabled(isWavelets);
    m_CoarseScale->setEnabled(isWavelets);

    m_PatchRadius->setEnabled(!isWavelets);
    m_SearchRadius->setEnabled(!isWavelets);
    m_Scattering->setEnabled(!isWavelets);
    m_CentralWeight->setEnabled(!isWavelets);
}

void DenoiseProfiledPlugin::changedParam(const OFX::InstanceChangedArgs& /*p_Args*/, const std::string& p_ParamName)
{
    if (p_ParamName == kParamMode || p_ParamName == kParamProfileMode || p_ParamName == kParamInputSpace)
    {
        updateEnabledness();
    }
}

bool DenoiseProfiledPlugin::isIdentity(const OFX::IsIdentityArguments& p_Args, OFX::Clip*& p_IdentityClip, double& p_IdentityTime)
{
    const DenoiseParams p = fetchParams(p_Args.time);
    if (p.viewMode == kViewOriginal ||
        p.mix <= 1e-6f ||
        p.strength <= 1e-6f ||
        (p.lumaStrength <= 1e-6f && p.chromaStrength <= 1e-6f))
    {
        p_IdentityClip = m_SrcClip;
        p_IdentityTime = p_Args.time;
        return true;
    }
    return false;
}

void DenoiseProfiledPlugin::render(const OFX::RenderArguments& p_Args)
{
    const OFX::BitDepthEnum dstDepth = m_DstClip->getPixelDepth();
    const bool depthOk = (dstDepth == OFX::eBitDepthFloat) ||
                         (dstDepth == OFX::eBitDepthUShort) ||
                         (dstDepth == OFX::eBitDepthUByte);

    if (depthOk && (m_DstClip->getPixelComponents() == OFX::ePixelComponentRGBA))
    {
        std::unique_ptr<OFX::Image> dst(m_DstClip->fetchImage(p_Args.time));
        std::unique_ptr<OFX::Image> src(m_SrcClip->fetchImage(p_Args.time));
        if (!dst || !src)
        {
            OFX::throwSuiteStatusException(kOfxStatFailed);
        }
        if ((src->getPixelDepth() != dst->getPixelDepth()) ||
            (src->getPixelComponents() != dst->getPixelComponents()))
        {
            OFX::throwSuiteStatusException(kOfxStatErrValue);
        }

        DenoiseProcessor proc(*this, m_CudaWs);
        proc.setDstImg(dst.get());
        proc.setSrcImg(src.get());
        proc.setGPURenderArgs(p_Args);
        proc.setRenderWindow(p_Args.renderWindow);
        proc.setParams(fetchParams(p_Args.time));
        proc.run(p_Args.isEnabledCudaRender && (dstDepth == OFX::eBitDepthFloat));
    }
    else
    {
        OFX::throwSuiteStatusException(kOfxStatErrUnsupported);
    }
}

////////////////////////////////////////////////////////////////////////////////

using namespace OFX;

static DoubleParamDescriptor* defineSlider(
    ImageEffectDescriptor& desc,
    const char* name,
    const char* label,
    const char* hint,
    double defVal,
    double minVal,
    double maxVal,
    double dispMin,
    double dispMax,
    double inc,
    GroupParamDescriptor* parent,
    PageParamDescriptor* page)
{
    DoubleParamDescriptor* p = desc.defineDoubleParam(name);
    p->setLabels(label, label, label);
    p->setScriptName(name);
    p->setHint(hint);
    p->setDefault(defVal);
    p->setRange(minVal, maxVal);
    p->setDisplayRange(dispMin, dispMax);
    p->setIncrement(inc);
    if (parent) p->setParent(*parent);
    if (page) page->addChild(*p);
    return p;
}

static IntParamDescriptor* defineIntSlider(
    ImageEffectDescriptor& desc,
    const char* name,
    const char* label,
    const char* hint,
    int defVal,
    int minVal,
    int maxVal,
    GroupParamDescriptor* parent,
    PageParamDescriptor* page)
{
    IntParamDescriptor* p = desc.defineIntParam(name);
    p->setLabels(label, label, label);
    p->setScriptName(name);
    p->setHint(hint);
    p->setDefault(defVal);
    p->setRange(minVal, maxVal);
    p->setDisplayRange(minVal, maxVal);
    if (parent) p->setParent(*parent);
    if (page) page->addChild(*p);
    return p;
}

DenoiseProfiledPluginFactory::DenoiseProfiledPluginFactory()
    : OFX::PluginFactoryHelper<DenoiseProfiledPluginFactory>(kPluginIdentifier, kPluginVersionMajor, kPluginVersionMinor)
{
}

void DenoiseProfiledPluginFactory::describe(OFX::ImageEffectDescriptor& p_Desc)
{
    p_Desc.setLabels(kPluginName, kPluginName, kPluginName);
    p_Desc.setPluginGrouping(kPluginGrouping);
    p_Desc.setPluginDescription(kPluginDescription);

    p_Desc.addSupportedContext(eContextFilter);
    p_Desc.addSupportedContext(eContextGeneral);

    p_Desc.addSupportedBitDepth(eBitDepthFloat);
    p_Desc.addSupportedBitDepth(eBitDepthUShort);
    p_Desc.addSupportedBitDepth(eBitDepthUByte);

    p_Desc.setSingleInstance(false);
    p_Desc.setHostFrameThreading(false);
    p_Desc.setSupportsMultiResolution(kSupportsMultiResolution);
    p_Desc.setSupportsTiles(kSupportsTiles);
    p_Desc.setTemporalClipAccess(false);
    p_Desc.setRenderTwiceAlways(false);
    p_Desc.setSupportsMultipleClipPARs(kSupportsMultipleClipPARs);

    // Only advertise Resolve's CUDA OFX properties when the host supports them,
    // so standard OFX 1.4 hosts (Lightworks, Natron, Nuke) load cleanly without throwing.
    const OFX::ImageEffectHostDescription* hostDesc = OFX::getImageEffectHostDescription();
    if (hostDesc && hostDesc->supportsCudaRender)
    {
        p_Desc.setSupportsCudaRender(true);
        if (hostDesc->supportsCudaStream)
        {
            p_Desc.setSupportsCudaStream(true);
        }
    }
}

void DenoiseProfiledPluginFactory::describeInContext(OFX::ImageEffectDescriptor& p_Desc, OFX::ContextEnum /*p_Context*/)
{
    ClipDescriptor* srcClip = p_Desc.defineClip(kOfxImageEffectSimpleSourceClipName);
    srcClip->addSupportedComponent(ePixelComponentRGBA);
    srcClip->setTemporalClipAccess(false);
    srcClip->setSupportsTiles(kSupportsTiles);
    srcClip->setIsMask(false);

    ClipDescriptor* dstClip = p_Desc.defineClip(kOfxImageEffectOutputClipName);
    dstClip->addSupportedComponent(ePixelComponentRGBA);
    dstClip->setSupportsTiles(kSupportsTiles);

    PageParamDescriptor* page = p_Desc.definePageParam("Controls");

    // Mode selector
    {
        ChoiceParamDescriptor* p = p_Desc.defineChoiceParam(kParamMode);
        p->setLabels("Mode", "Mode", "Mode");
        p->setHint("Denoising algorithm: darktable Wavelets (Y0U0V0 or RGB) or Non-Local Means");
        p->appendOption("Wavelets (Y0U0V0)", "Orthonormal luminance/chroma wavelet shrinkage (fast, best for color noise)");
        p->appendOption("Wavelets (RGB)",    "Per-channel RGB wavelet shrinkage");
        p->appendOption("Non-Local Means",   "Patch-similarity averaging (best fine texture preservation)");
        p->setDefault(kModeWaveletsY0U0V0);
        page->addChild(*p);
    }

    // Input color space / transfer
    {
        ChoiceParamDescriptor* p = p_Desc.defineChoiceParam(kParamInputSpace);
        p->setLabels("Input Space", "Input Space", "Input Space");
        p->setHint("Transfer curve of the Resolve node input before applying Poisson-Gaussian VST");
        p->appendOption("sRGB / Rec.709",       "Standard DaVinci YRGB photo/video working space");
        p->appendOption("Linear (Scene-Referred)", "ACEScg / Linear RAW timeline");
        p->appendOption("DaVinci Intermediate", "DaVinci Wide Gamut / Intermediate");
        p->appendOption("Uniform (Bypass VST)", "Treat noise as uniform Gaussian (no transfer/VST)");
        p->setDefault(kSpaceSRGB);
        page->addChild(*p);
    }

    // Noise profile source
    {
        ChoiceParamDescriptor* p = p_Desc.defineChoiceParam(kParamProfileMode);
        p->setLabels("Noise Profile", "Noise Profile", "Noise Profile");
        p->setHint("Auto estimates per-channel Poisson+Gaussian noise directly from the image");
        p->appendOption("Auto Estimate", "Automatic per-channel Poisson-Gaussian MAD estimation");
        p->appendOption("Manual (a / b)", "Manual darktable Poisson (a) and Gaussian (b) coefficients");
        p->setDefault(kProfileAuto);
        page->addChild(*p);
    }

    // Core noise parameters
    defineSlider(p_Desc, kParamStrength, "Strength",
                 "Overall noise removal strength multiplier",
                 1.0, 0.0, 4.0, 0.0, 3.0, 0.05, nullptr, page);

    defineSlider(p_Desc, kParamPoissonA, "Poisson Noise (a x1e-4)",
                 "Shot-noise variance slope a (in units of 1e-4; e.g. 2.0 = 0.0002)",
                 2.0, 0.0, 100.0, 0.0, 25.0, 0.1, nullptr, page);

    defineSlider(p_Desc, kParamGaussianB, "Read Noise (b x1e-5)",
                 "Gaussian read-noise variance b (in units of 1e-5; e.g. 1.0 = 0.00001)",
                 1.0, 0.0, 100.0, 0.0, 20.0, 0.1, nullptr, page);

    defineSlider(p_Desc, kParamShadowsBias, "Shadows",
                 "Adjust shadow denoising: negative preserves shadow detail, positive smooths shadows more",
                 0.0, -1.0, 1.0, -1.0, 1.0, 0.05, nullptr, page);

    defineSlider(p_Desc, kParamLumaStrength, "Luma Strength",
                 "Luminance denoising strength (lower retains natural film grain)",
                 0.7, 0.0, 2.0, 0.0, 2.0, 0.05, nullptr, page);

    defineSlider(p_Desc, kParamChromaStrength, "Chroma Strength",
                 "Chrominance (color noise) denoising strength",
                 1.2, 0.0, 2.5, 0.0, 2.5, 0.05, nullptr, page);

    // Wavelets group
    GroupParamDescriptor* grpWav = p_Desc.defineGroupParam(kParamGroupWavelets);
    grpWav->setLabels("Wavelets", "Wavelets", "Wavelets");
    grpWav->setHint("Multi-scale a-trous wavelet frequency controls");
    page->addChild(*grpWav);

    defineIntSlider(p_Desc, kParamWaveletScales, "Scales",
                    "Number of wavelet decomposition scales (5 matches darktable default)",
                    5, 2, 6, grpWav, page);
    defineSlider(p_Desc, kParamFineScale, "Fine Detail",
                 "Threshold multiplier for finest pixel-level noise (Scale 1)",
                 1.0, 0.0, 3.0, 0.0, 2.5, 0.05, grpWav, page);
    defineSlider(p_Desc, kParamMediumScale, "Medium Grain",
                 "Threshold multiplier for medium-frequency noise (Scales 2-3)",
                 1.0, 0.0, 3.0, 0.0, 2.5, 0.05, grpWav, page);
    defineSlider(p_Desc, kParamCoarseScale, "Coarse Blotches",
                 "Threshold multiplier for low-frequency blotchy noise (Scales 4+)",
                 1.0, 0.0, 3.0, 0.0, 2.5, 0.05, grpWav, page);

    // Non-Local Means group
    GroupParamDescriptor* grpNLM = p_Desc.defineGroupParam(kParamGroupNLM);
    grpNLM->setLabels("Non-Local Means", "Non-Local Means", "Non-Local Means");
    grpNLM->setHint("Patch similarity and search radius controls");
    grpNLM->setOpen(false);
    page->addChild(*grpNLM);

    defineIntSlider(p_Desc, kParamPatchRadius, "Patch Size",
                    "Comparison patch radius P (patch width = 2P+1; 1=3x3, 2=5x5)",
                    1, 1, 4, grpNLM, page);
    defineIntSlider(p_Desc, kParamSearchRadius, "Search Radius",
                    "Search window radius K (larger finds more similar patches, slower)",
                    5, 2, 9, grpNLM, page);
    defineSlider(p_Desc, kParamScattering, "Scattering",
                 "Expands search stride to suppress coarse low-frequency noise without extra cost",
                 0.0, 0.0, 4.0, 0.0, 4.0, 0.1, grpNLM, page);
    defineSlider(p_Desc, kParamCentralWeight, "Detail Recovery",
                 "Central pixel weight (higher preserves fine micro-texture)",
                 0.1, 0.0, 1.0, 0.0, 1.0, 0.02, grpNLM, page);

    // Output controls
    defineSlider(p_Desc, kParamMix, "Mix",
                 "Blend between original (0) and denoised (1)",
                 1.0, 0.0, 1.0, 0.0, 1.0, 0.05, nullptr, page);

    {
        ChoiceParamDescriptor* p = p_Desc.defineChoiceParam(kParamViewMode);
        p->setLabels("View", "View", "View");
        p->setHint("Inspect denoised output, amplified removed noise, or original");
        p->appendOption("Denoised",      "Final denoised image");
        p->appendOption("Removed Noise", "50% gray + 5x removed noise residual");
        p->appendOption("Original",      "Unprocessed input");
        p->setDefault(kViewDenoised);
        page->addChild(*p);
    }
}

ImageEffect* DenoiseProfiledPluginFactory::createInstance(OfxImageEffectHandle p_Handle, ContextEnum /*p_Context*/)
{
    return new DenoiseProfiledPlugin(p_Handle);
}

void OFX::Plugin::getPluginIDs(PluginFactoryArray& p_FactoryArray)
{
    static DenoiseProfiledPluginFactory denoisePlugin;
    p_FactoryArray.push_back(&denoisePlugin);
}
