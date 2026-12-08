#pragma once
// #include "../../include/AI/JDU/JDU.hlsl"

#if defined(MOX_JDU_INCLUDED) && MOX_JDU_INCLUDED >= 0ul && defined(MOX_SHADER_STRUCTURES)

namespace AI
{
namespace JDU
{
[[vk::binding(  0   ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<AI::JDU::GeneralData> JDUGeneral;

// the net : I -> N -> N -> 48 , I = MOX_JDU_INPUT , N = MOX_JDU_NEURONS . the input layer : I -> N ( the window 6 x 6 : 36 neighbours x 11 numbers + 16 numbers of the centre = 412 , the rest are zeros )
[[vk::binding(  1   ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> inputGradBuffer;
[[vk::binding(  2   ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> inputWeightBuffer;
[[vk::binding(  3   ,   MOX_JDU_INCLUDED    )]] ConstantBuffer<AI::OffsetData> inputOffsetBuffer;
[[vk::binding(  4   ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> inputStagingGradBuffer;
[[vk::binding(  5   ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> inputStagingWeightBuffer;
[[vk::binding(  6   ,   MOX_JDU_INCLUDED    )]] ConstantBuffer<AI::ptrData> inputPtrBuffer;
[[vk::binding(  7   ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<AI::Parameter> inputParamBuffer;

// the hidden layer : N -> N
[[vk::binding(  8   ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> hiddenGradBuffer;
[[vk::binding(  9   ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> hiddenWeightBuffer;
[[vk::binding(  10  ,   MOX_JDU_INCLUDED    )]] ConstantBuffer<AI::OffsetData> hiddenOffsetBuffer;
[[vk::binding(  11  ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> hiddenStagingGradBuffer;
[[vk::binding(  12  ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> hiddenStagingWeightBuffer;
[[vk::binding(  13  ,   MOX_JDU_INCLUDED    )]] ConstantBuffer<AI::ptrData> hiddenPtrBuffer;
[[vk::binding(  14  ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<AI::Parameter> hiddenParamBuffer;

// the output layer : N -> 48 ( one weight per neighbour : 36 of 48 are used , the matrix has to be a multiple of 16 )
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

#if defined(MOX_SCENE_IMAGES_INCLUDED) && defined(MOX_INDIRECT_PIXELS_INCLUDED)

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

uint2 directToJduPixel(const uint2 directPixel)
{
    const uint2 gridSize = jduSize();
    const float2 uv = (float2(directPixel) + 0.5f) / float2(directSize());
    return min(uint2(uv * float2(gridSize)) , gridSize - 1u);
}

void writePoolSample(const uint2 directPixel , const float3 radiance , const float hitDistance)
{
#if MOX_JDU_TRAINING_REQUIRED
    const uint2 pool = directToJduPixel(directPixel);   // the candidate : the block of this pixel
    if(all(gPixel(pool) == directPixel))
    {
        indirectPool[pool] = float4(radiance , 1.0f);
        jduHistory[pool] = float4(0.0f , 0.0f , 0.0f , hitDistance);   // xyz : JDU writes them itself later in the frame
    }
#endif
}

void writeResult(const uint2 p , const float3 result)
{
#if MOX_JDU_TRAINING_REQUIRED
    indirectPool[p] = float4(result , 1.0f);
#else
    indirectImage[p] = float4(result , 1.0f);
#endif
}

void writeHistoryCount(const uint2 p , const float count)
{
    float4 history = jduHistory[p];
    history.z = count;
    jduHistory[p] = history;
#if !MOX_JDU_TRAINING_REQUIRED
    diffuseHistoryImage[p] = float4(diffuseHistoryImage[p].r , count , 0.0f , 0.0f);
#endif
}

#endif

#if defined(MOX_NKPD_INCLUDED) && defined(MOX_COOP_VECTOR) && defined(MOX_SCENE_IMAGES_INCLUDED) && defined(MOX_INDIRECT_PIXELS_INCLUDED)

typedef Coop<MOX_JDU_NEURONS> CoopHidden;
typedef Coop<MOX_JDU_INPUT> CoopInput;
static const uint WINDOW = 6;                                           // the window of the neighbours : 6 x 6 cells of the grid ( -2 .. 3 from the cell BELOW the pixel : 3 cells on each side )
static const uint PIXEL_COUNT = WINDOW * WINDOW;                        // 36 neighbours
static const uint OUTPUT_COUNT = 48;                                    // the size of the output of the net : PIXEL_COUNT rounded up to 16
static const uint FEATURE_COUNT = 11;                                   // the numbers of a neighbour : colour ( 3 ) , the offset x and y , the noise ( variance ) , the difference of the luminance with the centre , the change in time , the history , the normal , the plane
static const uint CONTEXT_COUNT = AI::NKPD::CONTEXT_COUNT;              // 16 numbers of the centre
static const uint DATA_COUNT = MOX_JDU_INPUT;                           // the input of the net ( FEATURE_COUNT * PIXEL_COUNT + CONTEXT_COUNT = 412 are used , the rest are zeros )
static const float POSITION_DIFF_TOLERANCE = 16.0f;
static const float SURFACE_RANGE_PIXELS = 64.0f;    // the distance on the surface ( the pixels of the footprint ) that is 1.0 for the net
static const float EDGE_DEPTH_RANGE = 0.1f;        // the relative jump of the depth between the neighbour pixels that is 1.0 for the net ( NKPD_DEPTH_CUTOFF is 0.2 : another surface )

#if MOX_JDU_TRAINING_REQUIRED
static const float JDU_MAX_ACCUM_FRAMES = AI::NKPD::MAX_ACCUM_FRAMES / 4.0f;
#else
static const float JDU_MAX_ACCUM_FRAMES = AI::NKPD::MAX_ACCUM_FRAMES;
#endif

static const float JDU_INPUT_HISTORY_FRAMES = AI::NKPD::MAX_ACCUM_FRAMES / 4.0f;
static const float PRIOR_RADIUS_CELLS = 3.0f;      // the radius of the tent of the prior of the weights ( the cells of the grid ) : 1.0 = the exact bilinear ( 4 cells ) . the window is 6 x 6 , the cells are up to 3 cells away : 3.0 keeps some weight for all of them , the net cuts the far ones itself
static const float WEIGHT_EPSILON = 1e-5f;          // the sum of the weights below it : there is no neighbour that fits
static const float NORMAL_POWER = 64.0f;
static const float JDU_TEACHER_CONFIDENT_COUNT = 8.0f;   // the teacher ( NKPD ) has at least this count of the history in the pixel : its signal can be trusted
static const float JDU_TEACHER_UNSURE_WEIGHT = 0.25f;    // the weight of the sample for the gradient when the teacher is NOT sure ( its signal is noisy : 1 = as the others , 0 = the sample is not used ) . the loss of the log is not weighted

struct JDUOptimal
{
    bool validUV;
    uint2 prevCoord;      // the pixel of the full resolution in the last frame ( the reprojection of currentCoord )
    uint2 currentCoord;   // the pixel of the FULL resolution that the net works for : the centre . the G buffer of the centre is read by it
    uint2 cell;           // the pixel of the grid of JDU that contains currentCoord : the colour , the history and the counter of the centre lie there
    uint2 prevCell;       // the same for prevCoord
    float3 prevColor;     // the history of the centre : the result of the last frame , BILINEAR ( 4 cells of the grid , the weights by the real position of the pixel that the cell looked at , every cell is checked by the geometry )
    float prevCount;      // the count of the history ( the same weights )
    float2 prevMoments;   // the moments of the luminance ( the same weights )
};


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

// the count that goes into the history of THIS frame : the same formula as in fillFirstLayerVector . history is what askJDU gives ( it is already 1 when there is no history , so it can not be used without validUV )
float nextHistoryCount(const JDUOptimal info , const float history)
{
    return info.validUV ? min(history + 1.0f , JDU_MAX_ACCUM_FRAMES) : 1.0f;
}

void writeHistory(const JDUOptimal info)
{
    const float prevCount = info.prevCount;
    const float3 raw = readInput(info.cell);
    const float varLum = min(luminance(raw) , AI::NKPD::NKPD_VARIANCE_LUM_MAX);
    const float2 cur = float2(varLum , varLum * varLum);
    const float2 prevMoments = info.validUV ? info.prevMoments : cur;
    const float alpha = info.validUV ? max(1.0f / (prevCount + 1.0f) , 1.0f / JDU_MAX_ACCUM_FRAMES) : 1.0f;

    float4 history = jduHistory[info.cell];
    history.xy = lerp(prevMoments , cur , alpha);
    jduHistory[info.cell] = history;
    writeHistoryCount(info.cell , nextHistoryCount(info , prevCount));
}

float3 readIdeal(const uint2 directPixel)
{
#if MOX_JDU_TRAINING_REQUIRED
    return indirectImage[directPixel].xyz;
#else
    return indirectFullImage[directPixel].xyz;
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

uint2 prevGPixel(const uint2 cell)
{
    return jduToDirectPixel(cell , indirectJitter(cell , generalBuffer.frameIndex - 1u));
}

JDUOptimal buildJDUInfo(const uint2 directPixel)
{
    const uint2 dSize = directSize();
    const float2 uv = (float2(directPixel) + 0.5f) / float2(dSize);
    const float2 prevUV = uv + motionVector[directPixel];
    const uint2 prevDirect = uint2(round(clamp(prevUV * float2(dSize) - 0.5f , float2(0.0f , 0.0f) , float2(dSize) - 1.0f)));

    JDUOptimal info;
    info.currentCoord = directPixel;
    info.prevCoord = prevDirect;
    info.cell = directToJduPixel(directPixel);
    info.prevCell = directToJduPixel(prevDirect);
    info.validUV = !(any(prevUV > float2(1.0f , 1.0f)) || any(prevUV < float2(0.0f , 0.0f))) && AI::NKPD::checkDisocclusion(directPixel , prevDirect);
    info.prevColor = float3(0.0f , 0.0f , 0.0f);
    info.prevCount = 0.0f;
    info.prevMoments = float2(0.0f , 0.0f);

    if(info.validUV)
    {
        const uint2 gSize = jduSize();
        const float cellPixels = float(dSize.x) / float(gSize.x);
        const float2 prevPoint = prevUV * float2(dSize);                       // the reprojected point , the pixels of the full resolution
        const int2 baseCell = int2(floor(prevUV * float2(gSize) - 0.5f));
        const float3 cP = positionImage[directPixel].xyz;
        const float3 cN = normalImage[directPixel].xyz;
        const float planeLimit = max(AI::NKPD::DISOCCLUSION_MIN_DISTANCE , length(cP - generalBuffer.playerPosition) * AI::NKPD::DISOCCLUSION_RELATIVE);

        float weightSum = 0.0f;
        float3 color = float3(0.0f , 0.0f , 0.0f);
        float count = 0.0f;
        float2 moments = float2(0.0f , 0.0f);

        [unroll]
        for(uint tap = 0 ; tap < 4 ; tap++)
        {
            const int2 offset = int2(int(tap & 1u) , int(tap >> 1u));
            const uint2 cell = uint2(clamp(baseCell + offset , int2(0 , 0) , int2(gSize) - 1));
            const uint2 pg = prevGPixel(cell);                                  // where this cell REALLY looked in the last frame ( the jitter )

            const float2 distance = abs((float2(pg) + 0.5f) - prevPoint) / (1.5f * cellPixels);
            const float weight = saturate(1.0f - distance.x) * saturate(1.0f - distance.y);

            const float4 prevPosition = prevPositionImage[pg];
            const bool fits = prevPosition.w != 0.0f && abs(dot(prevPosition.xyz - cP , cN)) <= planeLimit && dot(cN , prevNormalImage[pg].xyz) >= 0.7f;
            const float w = fits ? weight : 0.0f;

            const float4 h = prevJduHistory[cell];
            color += w * readPrevInput(cell);
            count += w * h.z;
            moments += w * h.xy;
            weightSum += w;
        }

        if(weightSum > 1e-4f)
        {
            const float inv = 1.0f / weightSum;
            info.prevColor = color * inv;
            info.prevCount = count * inv;
            info.prevMoments = moments * inv;
        }
        else
        {
            info.validUV = false;   // none of the 4 cells is the same surface : there is no history
        }
    }
    return info;
}


float jduRawOutput(const Coop48 o , const uint i)
{
    const float raw = float(coop::extractDynamic(o , i));
    return isfinite(raw) ? clamp(raw , -20.0f , 20.0f) : 0.0f;
}

void fillFirstLayerVector(JDUOptimal info , out float weights[PIXEL_COUNT] , out CoopInput firstLayerVector , out float3 radiances[PIXEL_COUNT] , const float stepSize = 1)
{
    const uint2 id = info.currentCoord;     // the pixel of the full resolution : the G buffer of the centre is its own
    const uint2 cell = info.cell;           // the grid of JDU : the colour , the history
    const uint2 pcell = info.prevCell;

    const float3 center = readInput(cell);
    const float history = info.prevCount;
    const uint2 gId = id;
    const float3 cN = normalImage[gId].xyz;
    const float cD = depthImage[gId];
    const float3 cP = positionImage[gId].xyz;
    const uint2 gridSz = jduSize();
    const uint width = gridSz.x;
    const uint height = gridSz.y;

    const float motionW = length(motionVector[gId] * float2(width , height));

    const float centerAlpha = info.validUV ? 1.0f / min(history + 1.0f , JDU_MAX_ACCUM_FRAMES) : 1.0f;
    const float3 centerPrev = info.prevColor;
    const float3 centerAccumulated = lerp(centerPrev , center , centerAlpha);
    const float centerLum = luminance(centerAccumulated);
    const float centerDeviation = info.validUV ? abs(luminance(center) - luminance(centerPrev)) : 0.5f * luminance(center);

    const float pixelFootprint = max(2.0f * cD / (abs(generalBuffer.projOnly[1][1]) * float(directSize().y)) , 1e-5f);
    float2 centerMoments = float2(0.0f , 0.0f);
    {
        const float centerVarLum = min(luminance(center) , AI::NKPD::NKPD_VARIANCE_LUM_MAX);
        const float2 centerCur = float2(centerVarLum , centerVarLum * centerVarLum);
        const float2 centerPrevMoments = info.validUV ? info.prevMoments : centerCur;
        const float centerMomentAlpha = info.validUV ? max(1.0f / (history + 1.0f) , 1.0f / JDU_MAX_ACCUM_FRAMES) : 1.0f;
        centerMoments = lerp(centerPrevMoments , centerCur , centerMomentAlpha);
    }

    static const uint stride = FEATURE_COUNT;
    float data[DATA_COUNT] = (float[DATA_COUNT])0;

    const float2 gridPosition = (float2(id) + 0.5f) / float2(directSize()) * float2(width , height) - 0.5f;
    const int2 baseCell = int2(floor(gridPosition));
    const float2 fraction = gridPosition - float2(baseCell);
    const float cellPixels = float(directSize().x) / float(width);
    const float offsetRange = 0.5f * float(WINDOW) * cellPixels;   // half of the window ( 3 cells ) in the pixels of the full resolution : 1.0 for the net
    const float planeTolerance = max(0.05f , length(cP - generalBuffer.playerPosition) * 0.02f);

    [unroll]
    for(uint i = 0 ; i < PIXEL_COUNT ; i++)
    {
        const int2 window = int2(int(i % WINDOW) - 2 , int(i / WINDOW) - 2);     // -2 .. 3
        const uint base = i * stride;
        const int2 samplePos = baseCell + window;
        const float2 cellOffset = float2(window) - fraction;             // from the pixel to the neighbour , the cells
        const float2 tent = saturate(1.0f - abs(cellOffset) / PRIOR_RADIUS_CELLS);   // dx , dy : the distance from the pixel to the cell by the axes , in the cells
        const float prior = tent.x * tent.y;                                         // the bilinear base : smooth by the position , the net only corrects it ( sigmoid <= 1 )
        if(any(samplePos < int2(0 , 0)) || any(samplePos >= int2(width , height)))
        {
            weights[i] = 0.0f;
            radiances[i] = 0.0f;
            [unroll]
            for(uint k = 0 ; k < FEATURE_COUNT ; k++) data[base + k] = 0.0f;
            continue;
        }

        const uint2 gS = gPixel(uint2(samplePos));

        if(pixelCheck[gS] != COLOR_PIXEL)
        {
            weights[i] = 0.0f;
            radiances[i] = 0.0f;
            [unroll]
            for(uint k = 0 ; k < FEATURE_COUNT ; k++) data[base + k] = 0.0f;
            continue;
        }

        const float3 P = positionImage[gS].xyz;
        const float2 pixelOffset = clamp((float2(gS) - float2(gId)) / offsetRange , float2(-1.0f , -1.0f) , float2(1.0f , 1.0f));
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
            alpha = 1.0f / min(pHistory + 1.0f , JDU_MAX_ACCUM_FRAMES);
        }

        const float nRawLum = luminance(nInput);
        const float nPrevLum = luminance(prevInput);
        const float nDeviation = nValid ? abs(nRawLum - nPrevLum) : 0.5f * nRawLum;

        float2 newMoments = float2(0.0f , 0.0f);
        {
            const float varLumIn = min(luminance(nInput) , AI::NKPD::NKPD_VARIANCE_LUM_MAX);   // the cut : no fireflies , lum^2 is far from the float limit
            const float2 curMoments = float2(varLumIn , varLumIn * varLumIn);
            const float2 prevMoments = nValid ? prevJduHistory[prevPixel].xy : curMoments;
            const float momentAlpha = nValid ? max(1.0f / (pHistory + 1.0f) , 1.0f / JDU_MAX_ACCUM_FRAMES) : 1.0f;   // 1 / ( count + 1 ) , not lower than 1 / MAX_ACCUM_FRAMES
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

        const float planeW = exp(-2.0f * abs(dot(P - cP , cN)) / planeTolerance);     // the neighbour has to lie on the plane of the pixel ( the same as upsampleIndirect )
        weights[i] = (abs(cD - sDepth) / cD > AI::NKPD::NKPD_DEPTH_CUTOFF) ? 0.0f : depthW * normalW * planeW * prior;
        const float3 nCompressed = AI::NKPD::compressHDR(nInput);
        data[base + 0] = nCompressed.x;
        data[base + 1] = nCompressed.y;
        data[base + 2] = nCompressed.z;
        data[base + 3] = pixelOffset.x;                                      // from the pixel to the real sample of the neighbour , -1 .. 1
        data[base + 4] = pixelOffset.y;
        data[base + 5] = saturate(sqrt(finalVar) / (newMoments.x + 0.01f) * 0.25f);                              // the noise of the neighbour ( the variance of the history )
        data[base + 6] = (nLum - centerLum) / (nLum + centerLum + 0.01f);   // the difference of the luminance with the centre
        data[base + 7] = relativeDeviation;                                  // the change in time : |the luminance now - the luminance of the last frame| / the last one ( 0.5 where there is no history )
        data[base + 8] = nValid ? min(pHistory + 1.0f , JDU_INPUT_HISTORY_FRAMES) / JDU_INPUT_HISTORY_FRAMES : 0.0f;   // the history of the neighbour , 0 : there is none
        data[base + 9] = 1.0f - saturate(dot(sNormal , cN));                 // 0 = the same normal as the pixel
        data[base + 10] = saturate(abs(dot(P - cP , cN)) / planeTolerance);   // the distance from the plane of the pixel

        radiances[i] = nInput;
    }

    {
        const uint c0 = FEATURE_COUNT * PIXEL_COUNT;
        const float cLum = luminance(center);
        const float pLum = luminance(centerPrev);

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
        data[c0 + 9] = info.validUV ? min(history + 1.0f , JDU_INPUT_HISTORY_FRAMES) / JDU_INPUT_HISTORY_FRAMES : 0.0f;
        data[c0 + 10] = (cLum - pLum) / (cLum + pLum + 0.01f);
        data[c0 + 11] = saturate(min(AI::NKPD::relMSE(center , centerPrev) , 4.0f) * 0.25f);
        data[c0 + 12] = maxDepthJump;         // the edge strength by the depth ( it was the deviation of the centre )
        data[c0 + 13] = log2(max(stepSize , 1.0f)) * 0.5f;
        data[c0 + 14] = saturate(log2(1.0f + centerLum) / log2(1.0f + 64.0f));
        data[c0 + 15] = saturate(log2(1.0f + cD) / log2(1.0f + 100.0f));
    }

#if MOX_JDU_INPUT != 416
#error construct416 below : another size of MOX_JDU_INPUT needs its own construct
#endif
#define JDU_ROW(i) float16_t(data[(i) + 0]) , float16_t(data[(i) + 1]) , float16_t(data[(i) + 2]) , float16_t(data[(i) + 3]) , float16_t(data[(i) + 4]) , float16_t(data[(i) + 5]) , float16_t(data[(i) + 6]) , float16_t(data[(i) + 7]) , float16_t(data[(i) + 8]) , float16_t(data[(i) + 9]) , float16_t(data[(i) + 10]) , float16_t(data[(i) + 11]) , float16_t(data[(i) + 12]) , float16_t(data[(i) + 13]) , float16_t(data[(i) + 14]) , float16_t(data[(i) + 15])
    firstLayerVector = coop::construct416(JDU_ROW(0) , JDU_ROW(16) , JDU_ROW(32) , JDU_ROW(48) , JDU_ROW(64) , JDU_ROW(80) , JDU_ROW(96) , JDU_ROW(112) , JDU_ROW(128) , JDU_ROW(144) , JDU_ROW(160) , JDU_ROW(176) , JDU_ROW(192) , JDU_ROW(208) , JDU_ROW(224) , JDU_ROW(240) , JDU_ROW(256) , JDU_ROW(272) , JDU_ROW(288) , JDU_ROW(304) , JDU_ROW(320) , JDU_ROW(336) , JDU_ROW(352) , JDU_ROW(368) , JDU_ROW(384) , JDU_ROW(400));
#undef JDU_ROW
}


float3 forwardJDU(const AI::NKPD::NKPDBuffers net , JDUOptimal info ,
                  out CoopInput x , out CoopHidden z1 , out CoopHidden h1 , out CoopHidden z2 , out CoopHidden h2 ,
                  out Coop48 o , out float weights[PIXEL_COUNT] , out float3 radiances[PIXEL_COUNT] ,
                  out float history , const float stepSize = 1.0f)
{
    CoopInput input;
    fillFirstLayerVector(info , weights , input , radiances , stepSize);
    x = input;
    const AI::NKPD::BufPtr pInputWeights = AI::NKPD::BufPtr(net.inputPtr.pWeightBuffer);
    const AI::NKPD::BufPtr pHiddenWeights = AI::NKPD::BufPtr(net.hiddenPtr.pWeightBuffer);
    const AI::NKPD::BufPtr pOutputWeights = AI::NKPD::BufPtr(net.outputPtr.pWeightBuffer);

    CoopHidden inputResult = coop::matMulAdd<CoopHidden>(input , AI::NKPD::NP_F16 , pInputWeights.Get().data , 0 , AI::NKPD::NP_F16 ,
                                                   pInputWeights.Get().data , int(net.inputOffset.BIAS_OFFSET) , AI::NKPD::NP_F16 ,
                                                   MOX_JDU_NEURONS , MOX_JDU_INPUT , AI::NKPD::NP_LAYOUT_INFERENCING_OPTIMAL , false , MOX_JDU_INPUT * 2 , 0);

    inputResult = coop::clampFinite(inputResult);
    z1 = inputResult;
    inputResult = coop::leakyRelu(inputResult);
    h1 = inputResult;

    CoopHidden hiddenResult = coop::matMulAdd<CoopHidden>(inputResult , AI::NKPD::NP_F16 , pHiddenWeights.Get().data , 0 , AI::NKPD::NP_F16 ,
                                                    pHiddenWeights.Get().data , int(net.hiddenOffset.BIAS_OFFSET) , AI::NKPD::NP_F16 ,
                                                    MOX_JDU_NEURONS , MOX_JDU_NEURONS , AI::NKPD::NP_LAYOUT_INFERENCING_OPTIMAL , false , MOX_JDU_NEURONS * 2 , 0);

    hiddenResult = coop::clampFinite(hiddenResult);
    z2 = hiddenResult;
    hiddenResult = coop::leakyRelu(hiddenResult);
    h2 = hiddenResult;

    Coop48 outputResult = coop::matMulAdd<Coop48>(hiddenResult , AI::NKPD::NP_F16 , pOutputWeights.Get().data , 0 , AI::NKPD::NP_F16 ,
                                                  pOutputWeights.Get().data , int(net.outputOffset.BIAS_OFFSET) , AI::NKPD::NP_F16 ,
                                                  48 , MOX_JDU_NEURONS , AI::NKPD::NP_LAYOUT_INFERENCING_OPTIMAL , false , MOX_JDU_NEURONS * 2 , 0);

    outputResult = coop::clampFinite(outputResult);
    o = outputResult;

    float w[PIXEL_COUNT];
    float wSum = 0.0f;
    [unroll]
    for(uint i = 0 ; i < PIXEL_COUNT ; i++)
    {
        const float raw = jduRawOutput(outputResult , i);
        w[i] = weights[i] / (1.0f + exp(-raw));
        wSum += w[i];
    }

    const float3 center = readInput(info.cell);
    history = info.prevCount;   // the bilinear history of the reprojected point , see buildJDUInfo
    const float3 prev = info.prevColor;
    float alpha = 1.0f;
    if(info.validUV)
    {
        alpha = 1.0f / min(history + 1.0f , JDU_MAX_ACCUM_FRAMES);
    }
    else
    {
        history = 1.0f;
    }

    float3 sum = 0.0f;

    [unroll]
    for(uint j = 0 ; j < PIXEL_COUNT ; j++)
    {
        sum += w[j] * radiances[j];
    }

    float3 filtered = (wSum > WEIGHT_EPSILON) ? sum / wSum : lerp(prev , center , alpha);
    if(!all(isfinite(filtered))) filtered = all(isfinite(center)) ? center : float3(0.0f , 0.0f , 0.0f);
    return filtered;
}


float3 askJDU(JDUOptimal info , out float history , const float stepSize = 1.0f)
{
    CoopInput x ; CoopHidden z1 ; CoopHidden h1 ; CoopHidden z2 ; CoopHidden h2 ;
    Coop48 o ;
    float weights[PIXEL_COUNT];
    float3 radiances[PIXEL_COUNT];
    return forwardJDU(getJDUBuffers() , info , x , z1 , h1 , z2 , h2 , o , weights , radiances , history , stepSize);
}


void processBackStep(const AI::NKPD::NKPDBuffers net , const float3 ideal , JDUOptimal info , const bool valid , out float3 result , const float stepSize = 1.0f)
{
    CoopInput x ; CoopHidden z1 ; CoopHidden h1 ; CoopHidden z2 ; CoopHidden h2 ;
    Coop48 o ;
    float weights[PIXEL_COUNT];
    float3 radiances[PIXEL_COUNT];
    float history;
    result = forwardJDU(net , info , x , z1 , h1 , z2 , h2 , o , weights , radiances , history , stepSize);
    float dOut[PIXEL_COUNT];

    float wSum = 0.0f;
    [unroll]
    for(uint i = 0 ; i < PIXEL_COUNT ; i++)
    {
        const float raw = jduRawOutput(o , i);
        wSum += weights[i] / (1.0f + exp(-raw));
    }
    const float3 g = 2.0f * (result - ideal) / (result * result + 1e-3f);
    const bool useStep = valid && all(isfinite(g)) && isfinite(wSum) && wSum > WEIGHT_EPSILON;
    const bool teacherSure = diffuseHistoryImage[info.currentCoord].g >= JDU_TEACHER_CONFIDENT_COUNT;
    const float sampleWeight = teacherSure ? 1.0f : JDU_TEACHER_UNSURE_WEIGHT;
    if(useStep)
    {
        const float3 dr = result - ideal;
        const float lossValue = min(dot(dr * dr / (result * result + 1e-3f) , float3(1.0f , 1.0f , 1.0f)) * (1.0f / 3.0f) , 100.0f);
        const float3 rawCell = readInput(info.cell);
        const float3 db = rawCell - ideal;
        const float baseValue = min(dot(db * db / (rawCell * rawCell + 1e-3f) , float3(1.0f , 1.0f , 1.0f)) * (1.0f / 3.0f) , 100.0f);
        atomicAddFloat(JDUGeneral[0].loss , 1u , 0u , lossValue);
        atomicAddFloat(JDUGeneral[0].baseSum , 1u , 0u , baseValue);
        atomicAddFloat(JDUGeneral[0].lumSum , 1u , 0u , min(luminance(ideal) , 1000.0f));
        InterlockedAdd(JDUGeneral[0].lossCount , 1);
        const uint group = info.validUV ? 0u : 1u;
        atomicAddFloat(JDUGeneral[0].catLoss[group] , 1u , 0u , lossValue);
        atomicAddFloat(JDUGeneral[0].catBase[group] , 1u , 0u , baseValue);
        InterlockedAdd(JDUGeneral[0].catCount[group] , 1);
        const uint teacherGroup = teacherSure ? 2u : 3u;
        atomicAddFloat(JDUGeneral[0].catLoss[teacherGroup] , 1u , 0u , lossValue);
        atomicAddFloat(JDUGeneral[0].catBase[teacherGroup] , 1u , 0u , baseValue);
        InterlockedAdd(JDUGeneral[0].catCount[teacherGroup] , 1);
    }
    [unroll]
    for(uint i = 0 ; i < PIXEL_COUNT ; i++)
    {
        const float raw = jduRawOutput(o , i);
        const float s = 1.0f / (1.0f + exp(-raw));
        const float dw_draw = weights[i] * s * (1.0f - s);
        const float dL_dw = dot(g , radiances[i] - result) / max(wSum , WEIGHT_EPSILON);   // result = sum / wSum : d result / d w = ( c - result ) / wSum
        const float d = dL_dw * dw_draw * (1.0f / 16.0f) * sampleWeight;
        dOut[i] = (useStep && isfinite(d)) ? clamp(d , -30000.0f , 30000.0f) : 0.0f;
    }
    Coop48 inversedCoop = coop::construct48(float16_t(dOut[0]) , float16_t(dOut[1]) , float16_t(dOut[2]) , float16_t(dOut[3]) , float16_t(dOut[4]) , float16_t(dOut[5]) , float16_t(dOut[6]) , float16_t(dOut[7]) ,
                                            float16_t(dOut[8]) , float16_t(dOut[9]) , float16_t(dOut[10]) , float16_t(dOut[11]) , float16_t(dOut[12]) , float16_t(dOut[13]) , float16_t(dOut[14]) , float16_t(dOut[15]) ,
                                            float16_t(dOut[16]) , float16_t(dOut[17]) , float16_t(dOut[18]) , float16_t(dOut[19]) , float16_t(dOut[20]) , float16_t(dOut[21]) , float16_t(dOut[22]) , float16_t(dOut[23]) ,
                                            float16_t(dOut[24]) , float16_t(dOut[25]) , float16_t(dOut[26]) , float16_t(dOut[27]) , float16_t(dOut[28]) , float16_t(dOut[29]) , float16_t(dOut[30]) , float16_t(dOut[31]) ,
                                            float16_t(dOut[32]) , float16_t(dOut[33]) , float16_t(dOut[34]) , float16_t(dOut[35]) , float16_t(0.0f) , float16_t(0.0f) , float16_t(0.0f) , float16_t(0.0f) ,
                                            float16_t(0.0f) , float16_t(0.0f) , float16_t(0.0f) , float16_t(0.0f) , float16_t(0.0f) , float16_t(0.0f) , float16_t(0.0f) , float16_t(0.0f));   // 36 weights , the other 12 are not used : no gradient

    const AI::NKPD::BufPtr pInputWeights = AI::NKPD::BufPtr(net.inputPtr.pWeightBuffer);
    const AI::NKPD::BufPtr pHiddenWeights = AI::NKPD::BufPtr(net.hiddenPtr.pWeightBuffer);
    const AI::NKPD::BufPtr pOutputWeights = AI::NKPD::BufPtr(net.outputPtr.pWeightBuffer);

    const AI::NKPD::BufPtr pInputGrads = AI::NKPD::BufPtr(net.inputPtr.pGradBuffer);
    const AI::NKPD::BufPtr pHiddenGrads = AI::NKPD::BufPtr(net.hiddenPtr.pGradBuffer);
    const AI::NKPD::BufPtr pOutputGrads = AI::NKPD::BufPtr(net.outputPtr.pGradBuffer);

    coop::outerProduct(pOutputGrads.Get().data , 0 , inversedCoop , h2 , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , AI::NKPD::NP_F16 , MOX_JDU_NEURONS * 2);

    CoopHidden layer2 = coop::matMul<CoopHidden>(inversedCoop , AI::NKPD::NP_F16 , pOutputWeights.Get().data , int(net.outputOffset.TRAINING_W_OFFSET) , AI::NKPD::NP_F16 , MOX_JDU_NEURONS , 48 , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , true , MOX_JDU_NEURONS * 2 , 0);
    CoopHidden gate2 = coop::leakyReluGate(z2);
    CoopHidden dz2 = coop::mul(layer2 , gate2);
    coop::outerProduct(pHiddenGrads.Get().data , 0 , dz2 , h1 , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , AI::NKPD::NP_F16 , MOX_JDU_NEURONS * 2);

    CoopHidden layer1 = coop::matMul<CoopHidden>(dz2 , AI::NKPD::NP_F16 , pHiddenWeights.Get().data , int(net.hiddenOffset.TRAINING_W_OFFSET) , AI::NKPD::NP_F16 , MOX_JDU_NEURONS , MOX_JDU_NEURONS , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , true , MOX_JDU_NEURONS * 2 , 0);
    CoopHidden gate1 = coop::leakyReluGate(z1);
    CoopHidden dz1 = coop::mul(layer1 , gate1);
    coop::outerProduct(pInputGrads.Get().data , 0 , dz1 , x , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , AI::NKPD::NP_F16 , MOX_JDU_INPUT * 2);

    coop::reduceSum(pOutputGrads.Get().data , net.outputOffset.BIAS_GRAD_OFFSET , inversedCoop);
    coop::reduceSum(pHiddenGrads.Get().data , net.hiddenOffset.BIAS_GRAD_OFFSET , dz2);
    coop::reduceSum(pInputGrads.Get().data , net.inputOffset.BIAS_GRAD_OFFSET , dz1);
}

#endif

}
}

#endif
