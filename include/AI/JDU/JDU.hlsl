#pragma once
// #include "../../include/AI/JDU/JDU.hlsl"

#if defined(MOX_JDU_INCLUDED) && MOX_JDU_INCLUDED >= 0ul && defined(MOX_SHADER_STRUCTURES) && defined(MOX_NKPD_INCLUDED)

namespace AI
{
namespace JDU
{
[[vk::binding(  0   ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<AI::JDU::GeneralData> JDUGeneral;

// the net : 272 -> 128 -> 128 -> 16 . the input layer : 272 -> 128 ( 16 neighbours x 16 numbers + 16 numbers of the centre )
[[vk::binding(  1   ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> inputGradBuffer;
[[vk::binding(  2   ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> inputWeightBuffer;
[[vk::binding(  3   ,   MOX_JDU_INCLUDED    )]] ConstantBuffer<AI::OffsetData> inputOffsetBuffer;
[[vk::binding(  4   ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> inputStagingGradBuffer;
[[vk::binding(  5   ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> inputStagingWeightBuffer;
[[vk::binding(  6   ,   MOX_JDU_INCLUDED    )]] ConstantBuffer<AI::ptrData> inputPtrBuffer;
[[vk::binding(  7   ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<AI::Parameter> inputParamBuffer;

// the hidden layer : 128 -> 128
[[vk::binding(  8   ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> hiddenGradBuffer;
[[vk::binding(  9   ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> hiddenWeightBuffer;
[[vk::binding(  10  ,   MOX_JDU_INCLUDED    )]] ConstantBuffer<AI::OffsetData> hiddenOffsetBuffer;
[[vk::binding(  11  ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> hiddenStagingGradBuffer;
[[vk::binding(  12  ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> hiddenStagingWeightBuffer;
[[vk::binding(  13  ,   MOX_JDU_INCLUDED    )]] ConstantBuffer<AI::ptrData> hiddenPtrBuffer;
[[vk::binding(  14  ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<AI::Parameter> hiddenParamBuffer;

// the output layer : 128 -> 16 ( one weight per neighbour )
[[vk::binding(  15  ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> outputGradBuffer;
[[vk::binding(  16  ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> outputWeightBuffer;
[[vk::binding(  17  ,   MOX_JDU_INCLUDED    )]] ConstantBuffer<AI::OffsetData> outputOffsetBuffer;
[[vk::binding(  18  ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> outputStagingGradBuffer;
[[vk::binding(  19  ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> outputStagingWeightBuffer;
[[vk::binding(  20  ,   MOX_JDU_INCLUDED    )]] ConstantBuffer<AI::ptrData> outputPtrBuffer;
[[vk::binding(  21  ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<AI::Parameter> outputParamBuffer;

[[vk::image_format("rgba16f")]]
[[vk::binding(  22  ,   MOX_JDU_INCLUDED    )]] RWTexture2D<float4> indirectPool;       // the current frame ( ping pong : indirectrPools[frameIndex % 2] )
[[vk::image_format("rgba16f")]]
[[vk::binding(  23  ,   MOX_JDU_INCLUDED    )]] RWTexture2D<float4> prevIndirectPool;   // the previous frame

[[vk::image_format("rgba32f")]]
[[vk::binding(  24  ,   MOX_JDU_INCLUDED    )]] RWTexture2D<float4> jduHistory;         // the current frame ( ping pong )
[[vk::image_format("rgba32f")]]
[[vk::binding(  25  ,   MOX_JDU_INCLUDED    )]] RWTexture2D<float4> prevJduHistory;     // the previous frame

void adamStep(inout Parameter p , const float g , const float lr)
{
    static const float b1 = 0.9f;
    static const float b2 = 0.999f;
    p.m = p.m * b1 + (1.0f - b1) * g;
    p.v = p.v * b2 + (1.0f - b2) * g * g;
    const float m = p.m / (1.0f - pow(b1 , float(JDUGeneral[0].stepCount)));
    const float v = p.v / (1.0f - pow(b2 , float(JDUGeneral[0].stepCount)));
    const float epsilon = 1e-8f;
    p.w -= lr * m / (sqrt(v) + epsilon);
}

#if defined(MOX_COOP_VECTOR) && defined(MOX_SCENE_IMAGES_INCLUDED) && defined(MOX_INDIRECT_PIXELS_INCLUDED)

static const uint PIXEL_COUNT = AI::NKPD::PIXEL_COUNT;
static const uint FEATURE_COUNT = AI::NKPD::FEATURE_COUNT;
static const uint DATA_COUNT = AI::NKPD::DATA_COUNT;
static const float POSITION_DIFF_TOLERANCE = 16.0f;
static const float SURFACE_RANGE_PIXELS = 64.0f;    // the distance on the surface ( the pixels of the footprint ) that is 1.0 for the net
static const float EDGE_DEPTH_RANGE = 0.1f;        // the relative jump of the depth between the neighbour pixels that is 1.0 for the net ( NKPD_DEPTH_CUTOFF is 0.2 : another surface )
static const float OFFSET_RANGE_PIXELS = 32.0f;    // the offset ( the pixels of the full resolution ) that is 1.0 for the net : MAX_RADIUS_PIXELS of NKPD
#if MOX_JDU_TRAINING_REQUIRED
static const float NORMAL_POWER = 32.0f;     // the training : the softer mask gives the gradient to more neighbours
#else
static const float NORMAL_POWER = 128.0f;
#endif

struct JDUOptimal
{
    bool validUV;
    uint2 prevCoord;
    uint2 currentCoord;
};


uint2 jduSize()
{
#if MOX_JDU_TRAINING_REQUIRED
    uint width , height;
    indirectPool.GetDimensions(width , height);
    return uint2(width , height);
#else
    return indirectSize();
#endif
}

// the pixel of the G buffer that the pixel of the grid looks at : the same as indirectToDirectPixel , but the size of the grid is jduSize ( the render must use the same function for the pool )
uint2 jduToDirectPixel(const uint2 pixel , const float2 jitter01)
{
    const uint2 dSize = directSize();
    const float2 scale = float2(dSize) / float2(jduSize());
    return min(uint2((float2(pixel) + jitter01) * scale) , dSize - 1u);
}

uint2 gPixel(const uint2 pixel)
{
    return jduToDirectPixel(pixel , indirectJitter(pixel , generalBuffer.frameIndex));
}

// ---------------------------------------------------------------- the images : the training reads the pool , the inference reads the scene images

float3 readInput(const uint2 p)
{
#if MOX_JDU_TRAINING_REQUIRED
    return indirectPool[p].xyz;
#else
    return indirectImage[p].xyz;
#endif
}

float3 readPrevInput(const uint2 p)
{
#if MOX_JDU_TRAINING_REQUIRED
    return prevIndirectPool[p].xyz;
#else
    return prevIndirectImage[p].xyz;
#endif
}

float readHitDistance(const uint2 p)
{
#if MOX_JDU_TRAINING_REQUIRED
    return jduHistory[p].w;
#else
    return indirectDistance[p];
#endif
}

// the count of the history of the PREVIOUS frame ( at the reprojected pixel )
float readHistoryCount(const uint2 p)
{
    return prevJduHistory[p].z;
}

void writeResult(const uint2 p , const float3 result)
{
#if MOX_JDU_TRAINING_REQUIRED
    indirectPool[p] = float4(result , 1.0f);
#else
    indirectImage[p] = float4(result , 1.0f);
#endif
}

float3 readIdeal(const uint2 p)
{
#if MOX_JDU_TRAINING_REQUIRED
    return indirectImage[gPixel(p)].xyz;
#else
    return indirectImage[p].xyz;
#endif
}

AI::NKPD::NKPDBuffers getJDUBuffers()
{
    AI::NKPD::NKPDBuffers net;
    net.inputPtr = inputPtrBuffer;
    net.hiddenPtr = hiddenPtrBuffer;
    net.outputPtr = outputPtrBuffer;
    net.inputOffset = inputOffsetBuffer;
    net.hiddenOffset = hiddenOffsetBuffer;
    net.outputOffset = outputOffsetBuffer;
    return net;
}

JDUOptimal buildJDUInfo(const uint2 pixel)
{
    const uint2 gridSz = jduSize();
    const uint2 dSize = directSize();
    const uint2 g = gPixel(pixel);

    // the training has the real motion and the real history ( JDU writes it itself ) : no synthetic motion
    const float2 uv = (float2(pixel) + 0.5f) / float2(gridSz);
    const float2 prevUV = uv + motionVector[g];

    const float2 gUV = (float2(g) + 0.5f) / float2(dSize);
    const float2 gPrevUV = gUV + motionVector[g];
    const uint2 gPrev = uint2(round(clamp(gPrevUV * float2(dSize) - 0.5f , float2(0.0f , 0.0f) , float2(dSize) - 1.0f)));

    JDUOptimal info;
    info.currentCoord = pixel;
    info.prevCoord = uint2(round(clamp(prevUV * float2(gridSz) - 0.5f , float2(0.0f , 0.0f) , float2(gridSz) - 1.0f)));
    info.validUV = !(any(gPrevUV > float2(1.0f , 1.0f)) || any(gPrevUV < float2(0.0f , 0.0f))) && AI::NKPD::checkDisocclusion(g , gPrev);
    return info;
}


void fillFirstLayerVector(JDUOptimal info , out float weights[PIXEL_COUNT] , out Coop272 firstLayerVector , out float3 radiances[PIXEL_COUNT] , const float stepSize = 1)
{
    const uint2 id = info.currentCoord;
    const uint2 pid = info.prevCoord;

    const float3 center = readInput(id);
    const float history = readHistoryCount(pid);
    const uint2 gId = gPixel(id);
    const float3 cN = normalImage[gId].xyz;
    const float cD = depthImage[gId];
    const float3 cP = positionImage[gId].xyz;
    const float rawDistance = readHitDistance(id);
    float distance = rawDistance;
    const uint2 gridSz = jduSize();
    const uint width = gridSz.x;
    const uint height = gridSz.y;
    const float resolutionScale = float(gridSz.x) / float(directSize().x);
    distance = min(distance , AI::NKPD::MAX_HIT_DISTANCE);
    float radius = min(AI::NKPD::ComputeBlurRadius(AI::NKPD::NormalizeHitDistance(distance , cD , 0) , history) , AI::NKPD::MAX_RADIUS_PIXELS) * resolutionScale;

    const float motionW = length(motionVector[gId] * float2(width , height));

    const float centerAlpha = info.validUV ? 1.0f / min(history + 1.0f , AI::NKPD::MAX_ACCUM_FRAMES) : 1.0f;
    const float3 centerPrev = readPrevInput(pid);
    const float3 centerAccumulated = lerp(centerPrev , center , centerAlpha);
    const float centerLum = luminance(centerAccumulated);
    const float centerDeviation = info.validUV ? abs(luminance(center) - luminance(centerPrev)) : 0.5f * luminance(center);

    // the size of one pixel of the full resolution in the world at the distance of the centre ( the focal length is in projOnly [ 1 ][ 1 ] )
    const float pixelFootprint = max(2.0f * cD / (abs(generalBuffer.projOnly[1][1]) * float(directSize().y)) , 1e-5f);
    float2 centerMoments = float2(0.0f , 0.0f);
    {
        const float centerVarLum = min(luminance(center) , AI::NKPD::NKPD_VARIANCE_LUM_MAX);
        const float2 centerCur = float2(centerVarLum , centerVarLum * centerVarLum);
        const float2 centerPrevMoments = info.validUV ? prevJduHistory[pid].xy : centerCur;
        const float centerMomentAlpha = info.validUV ? max(1.0f / (history + 1.0f) , 1.0f / AI::NKPD::MAX_ACCUM_FRAMES) : 1.0f;
        centerMoments = lerp(centerPrevMoments , centerCur , centerMomentAlpha);
        jduHistory[id] = float4(centerMoments , info.validUV ? min(history + 1.0f , AI::NKPD::MAX_ACCUM_FRAMES) : 1.0f , rawDistance);
    }

    static const uint stride = FEATURE_COUNT;
    float data[DATA_COUNT] = (float[DATA_COUNT])0;

    uint patternSeed = initSeed(id.xy , generalBuffer.frameIndex);
    const float patternAngle = rand(patternSeed) * 2.0f * PI;
    const float2 patternRotation = float2(cos(patternAngle) , sin(patternAngle));

    [unroll]
    for(uint i = 0 ; i < PIXEL_COUNT ; i++)
    {
        const float2 poisson = PoissonDisk[i];
        const float2 turned = float2(poisson.x * patternRotation.x - poisson.y * patternRotation.y , poisson.x * patternRotation.y + poisson.y * patternRotation.x);
        float2 miss = turned * radius * stepSize;
        int2 samplePos = int2(id.xy) + int2(miss);
        if(any(samplePos < int2(0 , 0)) || any(samplePos >= int2(width , height)))
        {
            weights[i] = 0.0f;
            radiances[i] = 0.0f;
            [unroll]
            for(uint k = 0 ; k < FEATURE_COUNT ; k++) data[i * stride + k] = 0.0f;
            continue;
        }

        const uint2 gS = gPixel(uint2(samplePos));

        if(pixelCheck[gS] != COLOR_PIXEL)
        {
            weights[i] = 0.0f;
            radiances[i] = 0.0f;
            [unroll]
            for(uint k = 0 ; k < FEATURE_COUNT ; k++) data[i * stride + k] = 0.0f;
            continue;
        }

        const float3 P = positionImage[gS].xyz;
        const float pDiff = saturate(0.5f + 0.5f * clamp(dot(P - cP , cN) / POSITION_DIFF_TOLERANCE , -1.0f , 1.0f));
        const float surfaceDistance = length(P - cP) / pixelFootprint;
        const float surfaceNormalized = saturate(log2(1.0f + surfaceDistance) / log2(1.0f + SURFACE_RANGE_PIXELS));
        const float2 pixelOffset = clamp((float2(gS) - float2(gId)) / OFFSET_RANGE_PIXELS , float2(-1.0f , -1.0f) , float2(1.0f , 1.0f));
        float4 clipPos = mul(generalBuffer.prevViewProj , float4(P , 1.0f));
        float3 pos = clipPos.xyz / clipPos.w;
        float2 prevUV = pos.xy * 0.5f + 0.5f;
        prevUV.y = 1.0f - prevUV.y;
        const bool validUV = (prevUV.x >= 0.0f && prevUV.x <= 1.0f && prevUV.y >= 0.0f && prevUV.y <= 1.0f);
        uint2 prevPixel = min(uint2(max(prevUV * float2(uint2(width , height)) , 0.0f)) , uint2(width , height) - 1u);

        float3 nInput = readInput(samplePos);
        const float3 prevInput = readPrevInput(prevPixel);
        const float pHistory = readHistoryCount(prevPixel);

        const bool nValid = validUV && AI::NKPD::checkDisocclusion(gS , uvToDirectPixel(saturate(prevUV)));

        float alpha = 1.0f;
        if(nValid)
        {
            alpha = 1.0f / min(pHistory + 1.0f , AI::NKPD::MAX_ACCUM_FRAMES);
        }

        const float nRawLum = luminance(nInput);
        const float nPrevLum = luminance(prevInput);
        const float nDeviation = nValid ? abs(nRawLum - nPrevLum) : 0.5f * nRawLum;

        float2 newMoments = float2(0.0f , 0.0f);
        {
            const float varLumIn = min(luminance(nInput) , AI::NKPD::NKPD_VARIANCE_LUM_MAX);   // the cut : no fireflies , lum^2 is far from the float limit
            const float2 curMoments = float2(varLumIn , varLumIn * varLumIn);
            const float2 prevMoments = nValid ? prevJduHistory[prevPixel].xy : curMoments;
            const float momentAlpha = nValid ? max(1.0f / (pHistory + 1.0f) , 1.0f / AI::NKPD::MAX_ACCUM_FRAMES) : 1.0f;   // 1 / ( count + 1 ) , not lower than 1 / MAX_ACCUM_FRAMES
            newMoments = lerp(prevMoments , curMoments , momentAlpha);
        }
        const float finalVar = max(newMoments.y - newMoments.x * newMoments.x , 0.0f);

        nInput = lerp(prevInput , nInput , alpha);
        const float nLum = luminance(nInput);

        float sDepth = depthImage[gS];
        float3 sNormal = normalImage[gS].xyz;

        float depthW = exp(-abs(cD - sDepth) / cD * AI::NKPD::DEPTH_SIGMA);
        float normalW = pow(saturate(dot(sNormal , cN)) , NORMAL_POWER);

        const float relativeDeviation = min(nDeviation / ((nValid ? nPrevLum : nRawLum) + 0.01f) , 4.0f) * 0.25f;
        const float zScore = min(abs(luminance(nInput) - centerLum) / (nDeviation + centerDeviation + 0.05f * centerLum + 0.01f) , 8.0f) * 0.125f;

        weights[i] = (abs(cD - sDepth) / cD > AI::NKPD::NKPD_DEPTH_CUTOFF) ? 0.0f : depthW * normalW;
        const float3 nCompressed = AI::NKPD::compressHDR(nInput);
        const float3 pCompressed = AI::NKPD::compressHDR(prevInput);
        data[i * stride] = nCompressed.x;
        data[i * stride + 1] = nCompressed.y;
        data[i * stride + 2] = nCompressed.z;
        data[i * stride + 3] = pCompressed.x;
        data[i * stride + 4] = pCompressed.y;
        data[i * stride + 5] = pCompressed.z;
        data[i * stride + 6] = normalW;
        data[i * stride + 7] = 0.5f + 0.5f * pixelOffset.x;   // 3 . the real offset ( it was the random pattern of NKPD )
        data[i * stride + 8] = pDiff;                          // 1 . ( it was the hit distance )
        data[i * stride + 9] = (nLum - centerLum) / (nLum + centerLum + 0.01f);
        data[i * stride + 10] = surfaceNormalized;             // 2 . ( it was the dot of the normals : normalW is the same dot )
        data[i * stride + 11] = 0.5f + 0.5f * pixelOffset.y;
        data[i * stride + 12] = saturate(surfaceDistance / SURFACE_RANGE_PIXELS);   // 2 . the linear scale of the slot 10 ( it was the difference of the hit distance )
        data[i * stride + 13] = saturate(sqrt(finalVar) / (newMoments.x + 0.01f) * 0.25f);
        data[i * stride + 14] = relativeDeviation;
        data[i * stride + 15] = zScore;

        radiances[i] = nInput;
    }

    {
        const uint c0 = FEATURE_COUNT * PIXEL_COUNT;
        const float cLum = luminance(center);
        const float pLum = luminance(centerPrev);

        // the edge strength around the point that the centre looks at ( the 4 pixels of the G buffer of the full resolution around it ) : the normal that turns away and the depth that jumps are the borders of the surface , the light changes there
        // a neighbour that is not a colour pixel ( the sky ) is the silhouette : the strongest edge
        float minNormalDot = 1.0f;
        float maxDepthJump = 0.0f;
        static const int2 edgeOffsets[4] = { int2(1 , 0) , int2(-1 , 0) , int2(0 , 1) , int2(0 , -1) };
        [unroll]
        for(uint e = 0 ; e < 4 ; e++)
        {
            const uint2 gQ = uint2(clamp(int2(gId) + edgeOffsets[e] , int2(0 , 0) , int2(directSize()) - 1));
            if(pixelCheck[gQ] != COLOR_PIXEL)
            {
                minNormalDot = 0.0f;
                maxDepthJump = 1.0f;
                continue;
            }
            minNormalDot = min(minNormalDot , saturate(dot(cN , normalImage[gQ].xyz)));
            maxDepthJump = max(maxDepthJump , saturate(abs(depthImage[gQ] - cD) / max(cD , 1e-4f) / EDGE_DEPTH_RANGE));
        }

        data[c0 + 0] = AI::NKPD::compressHDR(center.x);
        data[c0 + 1] = AI::NKPD::compressHDR(center.y);
        data[c0 + 2] = AI::NKPD::compressHDR(center.z);
        data[c0 + 3] = AI::NKPD::compressHDR(centerPrev.x);
        data[c0 + 4] = AI::NKPD::compressHDR(centerPrev.y);
        data[c0 + 5] = AI::NKPD::compressHDR(centerPrev.z);
        data[c0 + 6] = AI::NKPD::compressHDR(pLum);
        data[c0 + 7] = 1.0f - minNormalDot;   // the edge strength by the normals : 0 = the plane , 1 = the sharp corner / the silhouette ( it was the hit distance )
        data[c0 + 8] = log2(1.0f + motionW) / log2(1.0f + 32.0f);
        data[c0 + 9] = info.validUV ? min(history + 1.0f , AI::NKPD::MAX_ACCUM_FRAMES) / AI::NKPD::MAX_ACCUM_FRAMES : 0.0f;
        data[c0 + 10] = (cLum - pLum) / (cLum + pLum + 0.01f);
        data[c0 + 11] = saturate(min(AI::NKPD::relMSE(center , centerPrev) , 4.0f) * 0.25f);
        data[c0 + 12] = maxDepthJump;         // the edge strength by the depth ( it was the deviation of the centre )
        data[c0 + 13] = log2(max(stepSize , 1.0f)) * 0.5f;
        data[c0 + 14] = saturate(log2(1.0f + centerLum) / log2(1.0f + 64.0f));
        data[c0 + 15] = saturate(log2(1.0f + cD) / log2(1.0f + 100.0f));
    }

    firstLayerVector = AI::NKPD::makeFirstLayerVector(data);
}

// ---------------------------------------------------------------- forward : the copy of forwardNKPD

float3 forwardJDU(const AI::NKPD::NKPDBuffers net , JDUOptimal info ,
                  out Coop272 x , out Coop128 z1 , out Coop128 h1 , out Coop128 z2 , out Coop128 h2 ,
                  out Coop16 o , out float weights[PIXEL_COUNT] , out float3 radiances[PIXEL_COUNT] ,
                  out float history , const float stepSize = 1.0f)
{
    Coop272 input;
    fillFirstLayerVector(info , weights , input , radiances , stepSize);
    x = input;
    const AI::NKPD::BufPtr pInputWeights = AI::NKPD::BufPtr(net.inputPtr.pWeightBuffer);
    const AI::NKPD::BufPtr pHiddenWeights = AI::NKPD::BufPtr(net.hiddenPtr.pWeightBuffer);
    const AI::NKPD::BufPtr pOutputWeights = AI::NKPD::BufPtr(net.outputPtr.pWeightBuffer);

    Coop128 inputResult = coop::matMulAdd<Coop128>(input , AI::NKPD::NP_F16 , pInputWeights.Get().data , 0 , AI::NKPD::NP_F16 ,
                                                   pInputWeights.Get().data , int(net.inputOffset.BIAS_OFFSET) , AI::NKPD::NP_F16 ,
                                                   128 , 272 , AI::NKPD::NP_LAYOUT_INFERENCING_OPTIMAL , false , 272 * 2 , 0);

    inputResult = coop::clampFinite(inputResult);
    z1 = inputResult;
    inputResult = coop::leakyRelu(inputResult);
    h1 = inputResult;

    Coop128 hiddenResult = coop::matMulAdd<Coop128>(inputResult , AI::NKPD::NP_F16 , pHiddenWeights.Get().data , 0 , AI::NKPD::NP_F16 ,
                                                    pHiddenWeights.Get().data , int(net.hiddenOffset.BIAS_OFFSET) , AI::NKPD::NP_F16 ,
                                                    128 , 128 , AI::NKPD::NP_LAYOUT_INFERENCING_OPTIMAL , false , 128 * 2 , 0);

    hiddenResult = coop::clampFinite(hiddenResult);
    z2 = hiddenResult;
    hiddenResult = coop::leakyRelu(hiddenResult);
    h2 = hiddenResult;

    Coop16 outputResult = coop::matMulAdd<Coop16>(hiddenResult , AI::NKPD::NP_F16 , pOutputWeights.Get().data , 0 , AI::NKPD::NP_F16 ,
                                                  pOutputWeights.Get().data , int(net.outputOffset.BIAS_OFFSET) , AI::NKPD::NP_F16 ,
                                                  16 , 128 , AI::NKPD::NP_LAYOUT_INFERENCING_OPTIMAL , false , 128 * 2 , 0);

    outputResult = coop::clampFinite(outputResult);
    o = outputResult;

    float w[PIXEL_COUNT];
    float wSum = 0.0f;
    [unroll]
    for(uint i = 0 ; i < PIXEL_COUNT ; i++)
    {
        const float raw = AI::NKPD::rawOutput(outputResult , i);
        w[i] = weights[i] / (1.0f + exp(-raw));
        wSum += w[i];
    }

    const uint2 id = info.currentCoord;
    const uint2 pid = info.prevCoord;
    const float3 center = readInput(id);
    history = readHistoryCount(pid);   // the reprojected pixel , see fillFirstLayerVector
    const float3 prev = readPrevInput(pid);
    float alpha = 1.0f;
    if(info.validUV)
    {
        alpha = 1.0f / min(history + 1.0f , AI::NKPD::MAX_ACCUM_FRAMES);
    }
    else
    {
        history = 1.0f;
    }

    float3 sum = lerp(prev , center , alpha);

    [unroll]
    for(uint j = 0 ; j < PIXEL_COUNT ; j++)
    {
        sum += w[j] * radiances[j];
    }

    float3 filtered = sum / (1.0f + wSum);
    if(!all(isfinite(filtered))) filtered = all(isfinite(center)) ? center : float3(0.0f , 0.0f , 0.0f);
    return filtered;
}


float3 askJDU(JDUOptimal info , out float history , const float stepSize = 1.0f)
{
    Coop272 x ; Coop128 z1 ; Coop128 h1 ; Coop128 z2 ; Coop128 h2 ;
    Coop16 o ;
    float weights[PIXEL_COUNT];
    float3 radiances[PIXEL_COUNT];
    return forwardJDU(getJDUBuffers() , info , x , z1 , h1 , z2 , h2 , o , weights , radiances , history , stepSize);
}


void processBackStep(const AI::NKPD::NKPDBuffers net , const float3 ideal , JDUOptimal info , const bool valid , out float3 result , const float stepSize = 1.0f)
{
    Coop272 x ; Coop128 z1 ; Coop128 h1 ; Coop128 z2 ; Coop128 h2 ;
    Coop16 o ;
    float weights[PIXEL_COUNT];
    float3 radiances[PIXEL_COUNT];
    float history;
    result = forwardJDU(net , info , x , z1 , h1 , z2 , h2 , o , weights , radiances , history , stepSize);
    float dOut[PIXEL_COUNT];

    float wSum = 0.0f;
    [unroll]
    for(uint i = 0 ; i < PIXEL_COUNT ; i++)
    {
        const float raw = AI::NKPD::rawOutput(o , i);
        wSum += weights[i] / (1.0f + exp(-raw));
    }
    const float3 g = 2.0f * (result - ideal) / (result * result + 1e-3f);
    const bool useStep = valid && all(isfinite(g)) && isfinite(wSum);
    [unroll]
    for(uint i = 0 ; i < PIXEL_COUNT ; i++)
    {
        const float raw = AI::NKPD::rawOutput(o , i);
        const float s = 1.0f / (1.0f + exp(-raw));
        const float dw_draw = weights[i] * s * (1.0f - s);
        const float dL_dw = dot(g , radiances[i] - result) / (1.0f + wSum);
        const float d = dL_dw * dw_draw * (1.0f / 16.0f);
        // the gradient is fp16 : it is cut , and a value that is not finite is 0
        dOut[i] = (useStep && isfinite(d)) ? clamp(d , -30000.0f , 30000.0f) : 0.0f;
    }
    Coop16 inversedCoop = coop::construct16(float16_t(dOut[0]) , float16_t(dOut[1]) , float16_t(dOut[2]) , float16_t(dOut[3])
                                          , float16_t(dOut[4]) , float16_t(dOut[5]) , float16_t(dOut[6]) , float16_t(dOut[7])
                                          , float16_t(dOut[8]) , float16_t(dOut[9]) , float16_t(dOut[10]) , float16_t(dOut[11])
                                          , float16_t(dOut[12]) , float16_t(dOut[13]) , float16_t(dOut[14]) , float16_t(dOut[15]));

    const AI::NKPD::BufPtr pInputWeights = AI::NKPD::BufPtr(net.inputPtr.pWeightBuffer);
    const AI::NKPD::BufPtr pHiddenWeights = AI::NKPD::BufPtr(net.hiddenPtr.pWeightBuffer);
    const AI::NKPD::BufPtr pOutputWeights = AI::NKPD::BufPtr(net.outputPtr.pWeightBuffer);

    const AI::NKPD::BufPtr pInputGrads = AI::NKPD::BufPtr(net.inputPtr.pGradBuffer);
    const AI::NKPD::BufPtr pHiddenGrads = AI::NKPD::BufPtr(net.hiddenPtr.pGradBuffer);
    const AI::NKPD::BufPtr pOutputGrads = AI::NKPD::BufPtr(net.outputPtr.pGradBuffer);

    coop::outerProduct(pOutputGrads.Get().data , 0 , inversedCoop , h2 , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , AI::NKPD::NP_F16 , 128 * 2);

    Coop128 layer2 = coop::matMul<Coop128>(inversedCoop , AI::NKPD::NP_F16 , pOutputWeights.Get().data , int(net.outputOffset.TRAINING_W_OFFSET) , AI::NKPD::NP_F16 , 128 , 16 , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , true , 128 * 2 , 0);
    Coop128 gate2 = coop::leakyReluGate(z2);
    Coop128 dz2 = coop::mul(layer2 , gate2);
    coop::outerProduct(pHiddenGrads.Get().data , 0 , dz2 , h1 , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , AI::NKPD::NP_F16 , 128 * 2);

    Coop128 layer1 = coop::matMul<Coop128>(dz2 , AI::NKPD::NP_F16 , pHiddenWeights.Get().data , int(net.hiddenOffset.TRAINING_W_OFFSET) , AI::NKPD::NP_F16 , 128 , 128 , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , true , 128 * 2 , 0);
    Coop128 gate1 = coop::leakyReluGate(z1);
    Coop128 dz1 = coop::mul(layer1 , gate1);
    coop::outerProduct(pInputGrads.Get().data , 0 , dz1 , x , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , AI::NKPD::NP_F16 , 272 * 2);

    coop::reduceSum(pOutputGrads.Get().data , net.outputOffset.BIAS_GRAD_OFFSET , inversedCoop);
    coop::reduceSum(pHiddenGrads.Get().data , net.hiddenOffset.BIAS_GRAD_OFFSET , dz2);
    coop::reduceSum(pInputGrads.Get().data , net.inputOffset.BIAS_GRAD_OFFSET , dz1);
}

#endif

}
}

#endif
