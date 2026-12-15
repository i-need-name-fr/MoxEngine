#pragma once
// #include "../../include/AI/MUD/MUD.hlsl"

#if defined(MOX_MUD_INCLUDED) && MOX_MUD_INCLUDED >= 0ul && defined(MOX_SHADER_STRUCTURES)

namespace AI
{
namespace MUD
{
[[vk::binding(  0   ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<AI::MUD::GeneralInfo> MUDGeneral;
[[vk::binding(  1   ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<AI::MUD::Cascade> MUDCascade;           // width , height , offset of every slot
[[vk::binding(  2   ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<AI::MUD::Weights> MUDTranslation;       // z of all the slots , one linear buffer : MUDTranslation[cascade.offset + y * cascade.width + x]

// down1
[[vk::binding(  3   ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<float> down1GradBuffer;
[[vk::binding(  4   ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<float> down1WeightBuffer;
[[vk::binding(  5   ,   MOX_MUD_INCLUDED    )]] ConstantBuffer<AI::OffsetData> down1OffsetBuffer;
[[vk::binding(  6   ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<float> down1StagingGradBuffer;
[[vk::binding(  7   ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<float> down1StagingWeightBuffer;
[[vk::binding(  8   ,   MOX_MUD_INCLUDED    )]] ConstantBuffer<AI::ptrData> down1PtrBuffer;
[[vk::binding(  9   ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<AI::Parameter> down1ParamBuffer;

// down2
[[vk::binding(  10  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<float> down2GradBuffer;
[[vk::binding(  11  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<float> down2WeightBuffer;
[[vk::binding(  12  ,   MOX_MUD_INCLUDED    )]] ConstantBuffer<AI::OffsetData> down2OffsetBuffer;
[[vk::binding(  13  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<float> down2StagingGradBuffer;
[[vk::binding(  14  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<float> down2StagingWeightBuffer;
[[vk::binding(  15  ,   MOX_MUD_INCLUDED    )]] ConstantBuffer<AI::ptrData> down2PtrBuffer;
[[vk::binding(  16  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<AI::Parameter> down2ParamBuffer;

// down3
[[vk::binding(  17  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<float> down3GradBuffer;
[[vk::binding(  18  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<float> down3WeightBuffer;
[[vk::binding(  19  ,   MOX_MUD_INCLUDED    )]] ConstantBuffer<AI::OffsetData> down3OffsetBuffer;
[[vk::binding(  20  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<float> down3StagingGradBuffer;
[[vk::binding(  21  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<float> down3StagingWeightBuffer;
[[vk::binding(  22  ,   MOX_MUD_INCLUDED    )]] ConstantBuffer<AI::ptrData> down3PtrBuffer;
[[vk::binding(  23  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<AI::Parameter> down3ParamBuffer;

// up1
[[vk::binding(  24  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<float> up1GradBuffer;
[[vk::binding(  25  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<float> up1WeightBuffer;
[[vk::binding(  26  ,   MOX_MUD_INCLUDED    )]] ConstantBuffer<AI::OffsetData> up1OffsetBuffer;
[[vk::binding(  27  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<float> up1StagingGradBuffer;
[[vk::binding(  28  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<float> up1StagingWeightBuffer;
[[vk::binding(  29  ,   MOX_MUD_INCLUDED    )]] ConstantBuffer<AI::ptrData> up1PtrBuffer;
[[vk::binding(  30  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<AI::Parameter> up1ParamBuffer;

// up2
[[vk::binding(  31  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<float> up2GradBuffer;
[[vk::binding(  32  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<float> up2WeightBuffer;
[[vk::binding(  33  ,   MOX_MUD_INCLUDED    )]] ConstantBuffer<AI::OffsetData> up2OffsetBuffer;
[[vk::binding(  34  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<float> up2StagingGradBuffer;
[[vk::binding(  35  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<float> up2StagingWeightBuffer;
[[vk::binding(  36  ,   MOX_MUD_INCLUDED    )]] ConstantBuffer<AI::ptrData> up2PtrBuffer;
[[vk::binding(  37  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<AI::Parameter> up2ParamBuffer;

// up3
[[vk::binding(  38  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<float> up3GradBuffer;
[[vk::binding(  39  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<float> up3WeightBuffer;
[[vk::binding(  40  ,   MOX_MUD_INCLUDED    )]] ConstantBuffer<AI::OffsetData> up3OffsetBuffer;
[[vk::binding(  41  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<float> up3StagingGradBuffer;
[[vk::binding(  42  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<float> up3StagingWeightBuffer;
[[vk::binding(  43  ,   MOX_MUD_INCLUDED    )]] ConstantBuffer<AI::ptrData> up3PtrBuffer;
[[vk::binding(  44  ,   MOX_MUD_INCLUDED    )]] RWStructuredBuffer<AI::Parameter> up3ParamBuffer;

// the denoised diffuse of the full resolution : the last layer writes it ( diffuseImage stays the raw signal ) , the last frame is the history
[[vk::image_format("rgba16f")]]
[[vk::binding(  45  ,   MOX_MUD_INCLUDED    )]] RWTexture2D<float4> diffuseResult;
[[vk::image_format("rgba16f")]]
[[vk::binding(  46  ,   MOX_MUD_INCLUDED    )]] RWTexture2D<float4> prevDiffuseResult;
// the same for the indirect light : the denoised indirect of the full resolution ( the history of its accumulation ) . the count of the history is the alpha of diffuseResult
[[vk::image_format("rgba16f")]]
[[vk::binding(  47  ,   MOX_MUD_INCLUDED    )]] RWTexture2D<float4> indirectResult;
[[vk::image_format("rgba16f")]]
[[vk::binding(  48  ,   MOX_MUD_INCLUDED    )]] RWTexture2D<float4> prevIndirectResult;

// the same slope as coop::LEAKY_SLOPE of CoopVec.hlsl ( the gate of the backward pass is coop::leakyReluGate ) : the activation of the whole net is the leaky relu
static const float LEAKY_SLOPE = 0.01f;

void unpackWeights(AI::MUD::Weights w , out float h[8])
{
    w.getZ(h);   // z of the 8 neurons ( the half of the struct that holds z )
}

// h = leakyRelu( z ) of one pixel of the slot ( the pixel is clamped to the slot ) , added to sum with the weight
void accumulateSlot(const uint slot , const int2 pixel , const float weight , inout float sum[8])
{
    const AI::MUD::Cascade c = MUDCascade[slot];
    const uint2 p = uint2(clamp(pixel , int2(0 , 0) , int2(int(c.width) - 1 , int(c.height) - 1)));
    float h[8];
    unpackWeights(MUDTranslation[c.offset + p.y * c.width + p.x] , h);
    [unroll]
    for(uint i = 0 ; i < 8 ; i++) sum[i] += weight * (h[i] > 0.0f ? h[i] : LEAKY_SLOPE * h[i]);
}

void readDownscale(const int2 pixel , const uint layer , out float h[8])
{
    float sum[8] = (float[8])0;
    const AI::MUD::Cascade current = MUDCascade[layer];
    const AI::MUD::Cascade source = MUDCascade[layer - 1u];

    if(any(pixel < int2(0 , 0)) || any(pixel >= int2(int(current.width) , int(current.height))))
    {
        h = sum;
        return;
    }

    const int2 origin = pixel * 2;
    float count = 0.0f;
    [unroll]
    for(uint i = 0 ; i < 4 ; i++)
    {
        const int2 tap = origin + int2(int(i & 1u) , int(i >> 1u));
        if(any(tap >= int2(int(source.width) , int(source.height)))) continue;
        accumulateSlot(layer - 1u , tap , 1.0f , sum);
        count += 1.0f;
    }

    const float inverse = count > 0.0f ? 1.0f / count : 0.0f;
    [unroll]
    for(uint k = 0 ; k < 8 ; k++) sum[k] *= inverse;
    h = sum;
}

// UPSCALE : the slot layer - 1 is SMALLER ( 2 x ) . the pixel of the layer reads the 4 pixels of the small one around its centre , bilinear
void readUpscale(const int2 pixel , const uint layer , out float h[8])
{
    float sum[8] = (float[8])0;
    const AI::MUD::Cascade current = MUDCascade[layer];
    const AI::MUD::Cascade source = MUDCascade[layer - 1u];

    if(any(pixel < int2(0 , 0)) || any(pixel >= int2(int(current.width) , int(current.height))))
    {
        h = sum;
        return;
    }

    // the centre of the pixel in the grid of the small slot : the centres of the pixels are at i + 0.5
    const float2 gridPosition = (float2(pixel) + 0.5f) * float2(float(source.width) / float(current.width) , float(source.height) / float(current.height)) - 0.5f;
    const float2 base = floor(gridPosition);
    const float2 fraction = gridPosition - base;

    [unroll]
    for(uint i = 0 ; i < 4 ; i++)
    {
        const int2 offset = int2(int(i & 1u) , int(i >> 1u));
        const float weight = (offset.x == 0 ? 1.0f - fraction.x : fraction.x) * (offset.y == 0 ? 1.0f - fraction.y : fraction.y);
        accumulateSlot(layer - 1u , int2(base) + offset , weight , sum);   // clamped : the edge repeats
    }
    h = sum;
}

// the SAME size : h = leakyRelu( z ) of the pixel of the slot ( the skip of the decoder , the input of the last layer ) , outside of the slot it is zero
void readSlot(const int2 pixel , const uint slot , out float h[8])
{
    float sum[8] = (float[8])0;
    const AI::MUD::Cascade c = MUDCascade[slot];
    if(all(pixel >= int2(0 , 0)) && all(pixel < int2(int(c.width) , int(c.height)))) accumulateSlot(slot , pixel , 1.0f , sum);
    h = sum;
}

}
}

#endif

#if defined(MOX_MUD_INCLUDED) && defined(MOX_COOP_VECTOR) && defined(MOX_NKPD_INCLUDED) && defined(MOX_SCENE_IMAGES_INCLUDED) && defined(MOX_INDIRECT_PIXELS_INCLUDED)

namespace AI
{
namespace MUD
{
static const uint WINDOW = 3;
static const uint PIXEL_COUNT = WINDOW * WINDOW;                    // 9 pixels of the window of the full resolution
static const uint FEATURE_COUNT = 8;                                // of one pixel : diffuse ( 3 ) , indirect ( 3 ) , the diff with the history of diffuse and of indirect
static const uint CENTER_OFFSET = PIXEL_COUNT * FEATURE_COUNT;      // 72 : the 8 numbers of the centre only
static const uint INPUT_COUNT = 80;
static const float STRONG_HISTORY_FRAMES = 32.0f;                   // the history is older : temporal accumulation is enough , the pixel does not need the net and as a neighbour it is skipped
static const float NO_HISTORY_DEVIATION = 0.5f;                     // the diff with the history where there is none ( the same as JDU )
static const float PLANE_RELATIVE = 0.02f;                          // the neighbour has to lie on the plane of the centre : the part of the distance to the player
static const float PLANE_MIN = 0.05f;

#if MOX_MUD_TRAINING_REQUIRED
float3 readDiffuse(const uint2 directPixel){return diffuseResult[directPixel].xyz;}
float3 readPrevDiffuse(const uint2 prevDirectPixel){return prevDiffuseImage[prevDirectPixel].xyz;}

uint2 poolSize()
{
    uint width , height;
    AI::JDU::indirectPool.GetDimensions(width , height);
    return uint2(width , height);
}

float3 readIndirect(const uint2 directPixel)
{
    const uint2 pSize = poolSize();
    const uint2 dSize = directSize();

    const float3 P = positionImage[directPixel].xyz;
    const float3 N = normalImage[directPixel].xyz;
    const float tolerance = max(0.05f , length(P - generalBuffer.playerPosition) * 0.02f);

    const float2 gridPosition = (float2(directPixel) + 0.5f) / float2(dSize) * float2(pSize) - 0.5f;
    const float2 base = floor(gridPosition);
    const float2 fraction = gridPosition - base;

    float3 sum = 0.0f;
    float weightSum = 0.0f;
    [unroll]
    for(int y = 0 ; y < 2 ; y++)
    {
        [unroll]
        for(int x = 0 ; x < 2 ; x++)
        {
            const uint2 tap = uint2(clamp(int2(base) + int2(x , y) , int2(0 , 0) , int2(pSize) - 1));
            const float bilinear = ((x == 0) ? 1.0f - fraction.x : fraction.x) * ((y == 0) ? 1.0f - fraction.y : fraction.y);

            const uint2 tapDirect = min(uint2((float2(tap) + indirectJitter(tap , generalBuffer.frameIndex)) * float2(dSize) / float2(pSize)) , dSize - 1u);
            if(pixelCheck[tapDirect] != COLOR_PIXEL) continue;

            const float planeDistance = abs(dot(positionImage[tapDirect].xyz - P , N));
            const float geometry = exp(-2.0f * planeDistance / tolerance) * pow(saturate(dot(N , normalImage[tapDirect].xyz)) , 16.0f);
            const float weight = bilinear * geometry;
            sum += AI::JDU::indirectPool[tap].xyz * weight;
            weightSum += weight;
        }
    }

    if(weightSum < 1e-5f) return AI::JDU::indirectPool[min(uint2((float2(directPixel) + 0.5f) / float2(dSize) * float2(pSize)) , pSize - 1u)].xyz;
    return sum / weightSum;
}

// the same for the last frame
float3 readPrevIndirect(const uint2 prevDirectPixel)
{
    const uint2 pSize = poolSize();
    const uint2 dSize = directSize();

    const float3 P = prevPositionImage[prevDirectPixel].xyz;
    const float3 N = prevNormalImage[prevDirectPixel].xyz;
    const float tolerance = max(0.05f , length(P - generalBuffer.playerPosition) * 0.02f);

    const float2 gridPosition = (float2(prevDirectPixel) + 0.5f) / float2(dSize) * float2(pSize) - 0.5f;
    const float2 base = floor(gridPosition);
    const float2 fraction = gridPosition - base;

    float3 sum = 0.0f;
    float weightSum = 0.0f;
    [unroll]
    for(int y = 0 ; y < 2 ; y++)
    {
        [unroll]
        for(int x = 0 ; x < 2 ; x++)
        {
            const uint2 tap = uint2(clamp(int2(base) + int2(x , y) , int2(0 , 0) , int2(pSize) - 1));
            const float bilinear = ((x == 0) ? 1.0f - fraction.x : fraction.x) * ((y == 0) ? 1.0f - fraction.y : fraction.y);

            const uint2 tapDirect = min(uint2((float2(tap) + indirectJitter(tap , generalBuffer.frameIndex - 1u)) * float2(dSize) / float2(pSize)) , dSize - 1u);
            if(prevPositionImage[tapDirect].w == 0.0f) continue;   // the sky of the last frame

            const float planeDistance = abs(dot(prevPositionImage[tapDirect].xyz - P , N));
            const float geometry = exp(-2.0f * planeDistance / tolerance) * pow(saturate(dot(N , prevNormalImage[tapDirect].xyz)) , 16.0f);
            const float weight = bilinear * geometry;
            sum += AI::JDU::prevIndirectPool[tap].xyz * weight;
            weightSum += weight;
        }
    }

    if(weightSum < 1e-5f) return AI::JDU::prevIndirectPool[min(uint2((float2(prevDirectPixel) + 0.5f) / float2(dSize) * float2(pSize)) , pSize - 1u)].xyz;
    return sum / weightSum;
}

#else

// the reads that depend on where the signals are kept : if the history of MUD lives in other images , only these change
float3 readDiffuse(const uint2 directPixel){return diffuseImage[directPixel].xyz;}
float3 readPrevDiffuse(const uint2 prevDirectPixel){return prevDiffuseResult[prevDirectPixel].xyz;}   // the denoised diffuse of the last frame
// indirect is on the low grid : bilinear , the taps are weighted by the geometry ( upsampleIndirect of IndirectPixels.hlsl , it reads this frame )
float3 readIndirect(const uint2 directPixel){return upsampleIndirect(directPixel);}

// the same for the last frame : the images of the last frame and the jitter of the last frame
float3 readPrevIndirect(const uint2 prevDirectPixel)
{
    const uint2 iSize = indirectSize();
    const uint2 dSize = directSize();
    if(all(iSize == dSize)) return prevIndirectImage[prevDirectPixel].xyz;

    const float3 P = prevPositionImage[prevDirectPixel].xyz;
    const float3 N = prevNormalImage[prevDirectPixel].xyz;
    const float tolerance = max(0.05f , length(P - generalBuffer.playerPosition) * 0.02f);

    const float2 gridPosition = (float2(prevDirectPixel) + 0.5f) / float2(dSize) * float2(iSize) - 0.5f;
    const float2 base = floor(gridPosition);
    const float2 fraction = gridPosition - base;

    float3 sum = 0.0f;
    float weightSum = 0.0f;
    [unroll]
    for(int y = 0 ; y < 2 ; y++)
    {
        [unroll]
        for(int x = 0 ; x < 2 ; x++)
        {
            const uint2 tap = uint2(clamp(int2(base) + int2(x , y) , int2(0 , 0) , int2(iSize) - 1));
            const float bilinear = ((x == 0) ? 1.0f - fraction.x : fraction.x) * ((y == 0) ? 1.0f - fraction.y : fraction.y);

            const uint2 tapDirect = prevDirectPixelOf(tap);
            if(prevPositionImage[tapDirect].w == 0.0f) continue;   // the sky of the last frame

            const float planeDistance = abs(dot(prevPositionImage[tapDirect].xyz - P , N));
            const float geometry = exp(-2.0f * planeDistance / tolerance) * pow(saturate(dot(N , prevNormalImage[tapDirect].xyz)) , 16.0f);
            const float weight = bilinear * geometry;
            sum += prevIndirectImage[tap].xyz * weight;
            weightSum += weight;
        }
    }

    if(weightSum < 1e-5f) return prevIndirectImage[directToIndirectPixel(prevDirectPixel)].xyz;
    return sum / weightSum;
}


#endif

// the pixel of the last frame by the motion vector , true : it is the same surface ( inside of the screen and no disocclusion )
bool reproject(const uint2 directPixel , out uint2 prevDirectPixel)
{
    const uint2 dSize = directSize();
    const float2 uv = (float2(directPixel) + 0.5f) / float2(dSize);
    const float2 prevUV = uv + motionVector[directPixel];
    prevDirectPixel = uint2(round(clamp(prevUV * float2(dSize) - 0.5f , float2(0.0f , 0.0f) , float2(dSize) - 1.0f)));
    return !(any(prevUV > float2(1.0f , 1.0f)) || any(prevUV < float2(0.0f , 0.0f))) && AI::NKPD::checkDisocclusion(directPixel , prevDirectPixel);
}

// the ceiling of the history of MUD ( its own , not the one of NKPD ) : the training uses a short one , like JDU ( MAX_ACCUM_FRAMES / 4 )
#if MOX_MUD_TRAINING_REQUIRED
static const float MAX_HISTORY_FRAMES = 24.0f / 4.0f;
#else
static const float MAX_HISTORY_FRAMES = 24.0f;
#endif

// the count of the history that the pixel had BEFORE this frame ( 0 : none ) . inference : the alpha of diffuseResult of the last frame in the reprojected pixel
// training : NKPD ( the teacher ) has already added this frame to diffuseHistoryImage.r of the pixel , so - 1 ( there is no history of the last frame left in that image )
float historyCountAt(const uint2 directPixel , const uint2 prevPixel)
{
#if MOX_MUD_TRAINING_REQUIRED
    return max(diffuseHistoryImage[directPixel].r - 1.0f , 0.0f);
#else
    return prevDiffuseResult[prevPixel].a;
#endif
}

// the history of the pixel : the 4 pixels of the last frame around the reprojected point , the weight = bilinear x geometry ( the plane and the normal , soft ) .
// a pixel that is not the same surface ( the sky , far from the plane , the normals differ ) does not take part . valid : at least one pixel fits
// ONE history for diffuse , indirect and the count ( the pixels are the same , so is the reprojection )
struct History
{
    float3 diffuse;
    float3 indirect;
    float count;
    bool valid;
};

History reprojectHistory(const uint2 directPixel)
{
    History history;
    history.diffuse = float3(0.0f , 0.0f , 0.0f);
    history.indirect = float3(0.0f , 0.0f , 0.0f);
    history.count = 0.0f;
    history.valid = false;

    const uint2 dSize = directSize();
    const float2 prevUV = (float2(directPixel) + 0.5f) / float2(dSize) + motionVector[directPixel];
    if(any(prevUV > float2(1.0f , 1.0f)) || any(prevUV < float2(0.0f , 0.0f))) return history;

    const float3 P = positionImage[directPixel].xyz;
    const float3 N = normalImage[directPixel].xyz;
    const float planeLimit = max(AI::NKPD::DISOCCLUSION_MIN_DISTANCE , length(P - generalBuffer.playerPosition) * AI::NKPD::DISOCCLUSION_RELATIVE);

    const float2 prevPoint = prevUV * float2(dSize) - 0.5f;
    const int2 base = int2(floor(prevPoint));
    const float2 fraction = prevPoint - float2(base);

    float weightSum = 0.0f;
    [unroll]
    for(uint tap = 0 ; tap < 4 ; tap++)
    {
        const int2 offset = int2(int(tap & 1u) , int(tap >> 1u));
        const int2 position = base + offset;
        if(any(position < int2(0 , 0)) || any(position >= int2(dSize))) continue;
        const uint2 q = uint2(position);

        const float bilinear = ((offset.x == 0) ? 1.0f - fraction.x : fraction.x) * ((offset.y == 0) ? 1.0f - fraction.y : fraction.y);

        const float4 prevPosition = prevPositionImage[q];
        if(prevPosition.w == 0.0f) continue;   // the sky of the last frame

        const float planeDistance = abs(dot(prevPosition.xyz - P , N));
        if(planeDistance > planeLimit) continue;
        const float normalDot = dot(N , prevNormalImage[q].xyz);
        if(normalDot < 0.7f) continue;

        const float geometry = exp(-2.0f * planeDistance / planeLimit) * pow(saturate(normalDot) , 16.0f);
        const float weight = bilinear * geometry;
        if(weight <= 0.0f) continue;

        history.diffuse += weight * readPrevDiffuse(q);
#if MOX_MUD_TRAINING_REQUIRED
        history.indirect += weight * prevIndirectImage[q].xyz;
#else
        history.indirect += weight * prevIndirectResult[q].xyz;
        history.count += weight * prevDiffuseResult[q].a;
#endif
        weightSum += weight;
    }

    if(weightSum < 1e-5f) return history;

    const float inverse = 1.0f / weightSum;
    history.diffuse *= inverse;
    history.indirect *= inverse;
#if MOX_MUD_TRAINING_REQUIRED
    // NKPD ( the teacher ) has already added this frame to diffuseHistoryImage.r of the pixel , so - 1 ( there is no history of the last frame left in that image )
    history.count = max(diffuseHistoryImage[directPixel].r - 1.0f , 0.0f);
#else
    history.count *= inverse;
#endif
    history.valid = true;
    return history;
}

// the count of the history that the pixel had BEFORE this frame ( 0 : none )
float readHistoryCount(const uint2 directPixel)
{
    return reprojectHistory(directPixel).count;
}

// the count that goes into the history of THIS frame
float nextHistoryCount(const uint2 directPixel)
{
    const History history = reprojectHistory(directPixel);
    return history.valid ? min(history.count + 1.0f , MAX_HISTORY_FRAMES) : 1.0f;
}

// the temporal accumulation of diffuse and indirect : lerp( the history , the signal , 1 / ( count + 1 ) ) , no history : the signal itself
void readAccumulatedSignals(const uint2 directPixel , out float3 diffuseResult , out float3 indirectResult)
{
    diffuseResult = readDiffuse(directPixel);
    indirectResult = readIndirect(directPixel);

    const History history = reprojectHistory(directPixel);
    if(!history.valid) return;

    const float alpha = 1.0f / min(history.count + 1.0f , MAX_HISTORY_FRAMES);
    diffuseResult = lerp(history.diffuse , diffuseResult , alpha);
    indirectResult = lerp(history.indirect , indirectResult , alpha);
}

float3 readAccumulatedDiffuse(const uint2 directPixel)
{
    float3 diffuse , indirect;
    readAccumulatedSignals(directPixel , diffuse , indirect);
    return diffuse;
}

float3 readAccumulatedIndirect(const uint2 directPixel)
{
    float3 diffuse , indirect;
    readAccumulatedSignals(directPixel , diffuse , indirect);
    return indirect;
}

// how far the signal is from its history ( relative ) , 0.5 : there is no history
float historyDeviation(const float3 current , const float3 previous , const bool valid)
{
    return valid ? saturate(abs(luminance(current) - luminance(previous)) / (luminance(previous) + 0.01f) * 0.25f) : NO_HISTORY_DEVIATION;
}

uint neighbourMask(const uint2 id)
{
    if(pixelCheck[id] != COLOR_PIXEL) return 0u;

    const uint2 dSize = directSize();
    const float3 cP = positionImage[id].xyz;
    const float3 cN = normalImage[id].xyz;
    const float cD = depthImage[id];
    const float planeTolerance = max(PLANE_MIN , length(cP - generalBuffer.playerPosition) * PLANE_RELATIVE);

    uint mask = 0u;
    [unroll]
    for(uint i = 0 ; i < PIXEL_COUNT ; i++)
    {
        const int2 window = int2(int(i % WINDOW) - 1 , int(i / WINDOW) - 1);
        const int2 position = int2(id) + window;

        if(any(position < int2(0 , 0)) || any(position >= int2(dSize))) continue;
        const uint2 q = uint2(position);

        if(any(window != 0))
        {
            if(pixelCheck[q] != COLOR_PIXEL) continue;
            if(abs(cD - depthImage[q]) / cD > AI::NKPD::NKPD_DEPTH_CUTOFF) continue;
            if(abs(dot(positionImage[q].xyz - cP , cN)) > planeTolerance) continue;
        }

        mask |= 1u << i;
    }
    return mask;
}

// the kernel of the output : 4 x 4 pixels ( -1 .. 2 from the pixel ) , the pixel i of the kernel is ( i % 4 - 1 , i / 4 - 1 ) . the logits : 0 .. 15 diffuse , 16 .. 31 indirect
static const uint KERNEL_WINDOW = 4;
static const uint KERNEL_COUNT = KERNEL_WINDOW * KERNEL_WINDOW;
int2 kernelOffset(const uint i){return int2(int(i % KERNEL_WINDOW) - 1 , int(i / KERNEL_WINDOW) - 1);}

// the mask of the kernel : the same geometry tests as neighbourMask , the pixel itself is always in
uint kernelMask(const uint2 id)
{
    if(pixelCheck[id] != COLOR_PIXEL) return 0u;

    const uint2 dSize = directSize();
    const float3 cP = positionImage[id].xyz;
    const float3 cN = normalImage[id].xyz;
    const float cD = depthImage[id];
    const float planeTolerance = max(PLANE_MIN , length(cP - generalBuffer.playerPosition) * PLANE_RELATIVE);

    uint mask = 0u;
    [unroll]
    for(uint i = 0 ; i < KERNEL_COUNT ; i++)
    {
        const int2 window = kernelOffset(i);
        const int2 position = int2(id) + window;

        if(any(position < int2(0 , 0)) || any(position >= int2(dSize))) continue;
        const uint2 q = uint2(position);

        if(any(window != 0))
        {
            if(pixelCheck[q] != COLOR_PIXEL) continue;
            if(abs(cD - depthImage[q]) / cD > AI::NKPD::NKPD_DEPTH_CUTOFF) continue;
            if(abs(dot(positionImage[q].xyz - cP , cN)) > planeTolerance) continue;
        }

        mask |= 1u << i;
    }
    return mask;
}

#define MUD_ROW(i) float16_t(data[(i) + 0]) , float16_t(data[(i) + 1]) , float16_t(data[(i) + 2]) , float16_t(data[(i) + 3]) , float16_t(data[(i) + 4]) , float16_t(data[(i) + 5]) , float16_t(data[(i) + 6]) , float16_t(data[(i) + 7]) , float16_t(data[(i) + 8]) , float16_t(data[(i) + 9]) , float16_t(data[(i) + 10]) , float16_t(data[(i) + 11]) , float16_t(data[(i) + 12]) , float16_t(data[(i) + 13]) , float16_t(data[(i) + 14]) , float16_t(data[(i) + 15])

bool fillFirstLayerVector(const uint2 id , out Coop80 firstLayerVector , out uint validMask)
{
    firstLayerVector = coop::splat80(float16_t(0.0f));
    validMask = neighbourMask(id);
    if(validMask == 0u) return false;

    const float centerHistory = readHistoryCount(id);
    const uint2 dSize = directSize();
    const uint2 iSize = indirectSize();
    const float3 cN = normalImage[id].xyz;
    const float cD = depthImage[id];

    float data[INPUT_COUNT] = (float[INPUT_COUNT])0;

    [unroll]
    for(uint i = 0 ; i < PIXEL_COUNT ; i++)
    {
        const int2 window = int2(int(i % WINDOW) - 1 , int(i / WINDOW) - 1);
        if((validMask & (1u << i)) == 0u) continue;
        const uint2 q = uint2(int2(id) + window);

        uint2 prevQ;
        const bool valid = reproject(q , prevQ);

        const float3 diffuse = readDiffuse(q);
        const float3 indirect = readIndirect(q);
        const float3 prevDiffuse = valid ? readPrevDiffuse(prevQ) : diffuse;
        const float3 prevIndirect = valid ? readPrevIndirect(prevQ) : indirect;

        const uint base = i * FEATURE_COUNT;
        const float3 cDiffuse = AI::NKPD::compressHDR(diffuse);
        const float3 cIndirect = AI::NKPD::compressHDR(indirect);
        data[base + 0] = cDiffuse.x;
        data[base + 1] = cDiffuse.y;
        data[base + 2] = cDiffuse.z;
        data[base + 3] = cIndirect.x;
        data[base + 4] = cIndirect.y;
        data[base + 5] = cIndirect.z;
        data[base + 6] = historyDeviation(diffuse , prevDiffuse , valid);
        data[base + 7] = historyDeviation(indirect , prevIndirect , valid);
    }

    {
        // the centre only : the normal , the depth , the roughness , the age of the history , where the pixel is inside of the cell of the low grid ( the net has to know which part of the block it is )
        const float2 gridPosition = (float2(id) + 0.5f) / float2(dSize) * float2(iSize) - 0.5f;
        const float2 phase = gridPosition - floor(gridPosition);

        data[CENTER_OFFSET + 0] = cN.x;
        data[CENTER_OFFSET + 1] = cN.y;
        data[CENTER_OFFSET + 2] = cN.z;
        data[CENTER_OFFSET + 3] = saturate(log2(1.0f + cD) / log2(1.0f + 100.0f));
        data[CENTER_OFFSET + 4] = roughnessImage[id];
        data[CENTER_OFFSET + 5] = min(centerHistory , STRONG_HISTORY_FRAMES) / STRONG_HISTORY_FRAMES;
        data[CENTER_OFFSET + 6] = phase.x;
        data[CENTER_OFFSET + 7] = phase.y;
    }

    firstLayerVector = coop::construct80(MUD_ROW(0) , MUD_ROW(16) , MUD_ROW(32) , MUD_ROW(48) , MUD_ROW(64));
    return true;
}
#undef MUD_ROW

}
}

#endif
