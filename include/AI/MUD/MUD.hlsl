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

[[vk::image_format("rgba16f")]]
[[vk::binding(  45  ,   MOX_MUD_INCLUDED    )]] RWTexture2D<float4> diffuseResult;
[[vk::image_format("rgba16f")]]
[[vk::binding(  46  ,   MOX_MUD_INCLUDED    )]] RWTexture2D<float4> prevDiffuseResult;
[[vk::image_format("rgba16f")]]
[[vk::binding(  47  ,   MOX_MUD_INCLUDED    )]] RWTexture2D<float4> indirectResult;
[[vk::image_format("rgba16f")]]
[[vk::binding(  48  ,   MOX_MUD_INCLUDED    )]] RWTexture2D<float4> prevIndirectResult;
[[vk::image_format("rgba16f")]]
[[vk::binding(  49  ,   MOX_MUD_INCLUDED    )]] RWTexture2D<float4> momentsResult;
[[vk::image_format("rgba16f")]]
[[vk::binding(  50  ,   MOX_MUD_INCLUDED    )]] RWTexture2D<float4> prevMoments;
// the accumulated signals of this frame ( ping pong , pure temporal : the history of the next frame ) . the alpha of diffuse : the count of the history BEFORE this frame , the alpha of indirect : neighbourMask of the pixel
[[vk::image_format("rgba16f")]]
[[vk::binding(  51  ,   MOX_MUD_INCLUDED    )]] RWTexture2D<float4> accumDiffuse;
[[vk::image_format("rgba16f")]]
[[vk::binding(  52  ,   MOX_MUD_INCLUDED    )]] RWTexture2D<float4> prevAccumDiffuse;
[[vk::image_format("rgba16f")]]
[[vk::binding(  53  ,   MOX_MUD_INCLUDED    )]] RWTexture2D<float4> accumIndirect;
[[vk::image_format("rgba16f")]]
[[vk::binding(  54  ,   MOX_MUD_INCLUDED    )]] RWTexture2D<float4> prevAccumIndirect;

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

// the pooling : every level is POOL times smaller on every axis ( POOL in MUD.hpp : poolFactor ) . the average over POOL x POOL pixels
static const uint POOL = 4;
static const uint POOL_AREA = POOL * POOL;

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

    const int2 origin = pixel * int(POOL);
    float count = 0.0f;
    [unroll]
    for(uint i = 0 ; i < POOL_AREA ; i++)
    {
        const int2 tap = origin + int2(int(i % POOL) , int(i / POOL));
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
static const uint FEATURE_COUNT = 11;                               // of one pixel : diffuse ( 3 ) , indirect ( 3 ) , the diff with the history of diffuse and of indirect , the noise of diffuse and of indirect , the age of the history
static const uint CENTER_OFFSET = PIXEL_COUNT * FEATURE_COUNT;      // 99 : the 13 numbers of the centre only
static const uint INPUT_COUNT = 112;                                // 99 + 13 numbers of the centre
static const float INPUT_HISTORY_FRAMES = 16.0f;                    // the age of the history of a neighbour is 1.0 for the net at this count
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
float3 readPrevDiffuse(const uint2 prevDirectPixel){return prevAccumDiffuse[prevDirectPixel].xyz;}   // the accumulated diffuse of the last frame ( before the kernel )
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
static const float MAX_HISTORY_FRAMES = 32.0f;   // 64 ( like JDU ) washes out a change of the light too slowly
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
    float4 moments;
    float count;
    bool valid;
};

// 1 : the history is read by 4 taps with bilinear weights ( smoother , ~4 times more reads ) . 0 : by the nearest pixel ( 1 tap )
#ifndef MOX_MUD_BILINEAR_HISTORY
#define MOX_MUD_BILINEAR_HISTORY 1
#endif
#if MOX_MUD_BILINEAR_HISTORY
static const uint HISTORY_TAPS = 4;
#else
static const uint HISTORY_TAPS = 1;
#endif

// P and N : the position and the normal of directPixel in this frame ( the caller already has them , e.g. from the cache )
History reprojectHistory(const uint2 directPixel , const float3 P , const float3 N)
{
    History history;
    history.diffuse = float3(0.0f , 0.0f , 0.0f);
    history.indirect = float3(0.0f , 0.0f , 0.0f);
    history.moments = float4(0.0f , 0.0f , 0.0f , 0.0f);
    history.count = 0.0f;
    history.valid = false;

    const uint2 dSize = directSize();
    const float2 prevUV = (float2(directPixel) + 0.5f) / float2(dSize) + motionVector[directPixel];
    if(any(prevUV > float2(1.0f , 1.0f)) || any(prevUV < float2(0.0f , 0.0f))) return history;

    const float planeLimit = max(AI::NKPD::DISOCCLUSION_MIN_DISTANCE , length(P - generalBuffer.playerPosition) * AI::NKPD::DISOCCLUSION_RELATIVE);

    const float3 viewDirection = normalize(P - generalBuffer.playerPosition);
    const float pixelFootprint = max(2.0f * length(P - generalBuffer.playerPosition) / (abs(generalBuffer.projOnly[1][1]) * float(dSize.y)) , 1e-5f);
    const float pointLimit = 2.0f * pixelFootprint / max(abs(dot(N , viewDirection)) , 0.25f);

    const float2 prevPoint = prevUV * float2(dSize) - 0.5f;
    const int2 base = int2(floor(prevPoint));
    const float2 fraction = prevPoint - float2(base);

    float weightSum = 0.0f;
    [unroll]
    for(uint tap = 0 ; tap < HISTORY_TAPS ; tap++)
    {
#if MOX_MUD_BILINEAR_HISTORY
        const int2 offset = int2(int(tap & 1u) , int(tap >> 1u));
        const int2 position = base + offset;
        const float bilinear = ((offset.x == 0) ? 1.0f - fraction.x : fraction.x) * ((offset.y == 0) ? 1.0f - fraction.y : fraction.y);
#else
        const int2 position = int2(floor(prevPoint + 0.5f));   // the nearest pixel of the last frame : 1 tap instead of 4
        const float bilinear = 1.0f;
#endif
        if(any(position < int2(0 , 0)) || any(position >= int2(dSize))) continue;
        const uint2 q = uint2(position);

        const float4 prevPosition = prevPositionImage[q];
        if(prevPosition.w == 0.0f) continue;   // the sky of the last frame

        const float planeDistance = abs(dot(prevPosition.xyz - P , N));
        if(planeDistance > planeLimit) continue;
        if(length(prevPosition.xyz - P) > pointLimit) continue;
        const float normalDot = dot(N , prevNormalImage[q].xyz);
        if(normalDot < 0.7f) continue;

        const float geometry = exp(-2.0f * planeDistance / planeLimit) * pow(saturate(normalDot) , 16.0f);
        const float weight = bilinear * geometry;
        if(weight <= 0.0f) continue;

        history.diffuse += weight * readPrevDiffuse(q);
        history.moments += weight * prevMoments[q];
#if MOX_MUD_TRAINING_REQUIRED
        history.indirect += weight * prevIndirectImage[q].xyz;
#else
        history.indirect += weight * prevAccumIndirect[q].xyz;
        history.count += weight * prevDiffuseResult[q].a;
#endif
        weightSum += weight;
    }

    if(weightSum < 1e-5f) return history;

    const float inverse = 1.0f / weightSum;
    history.diffuse *= inverse;
    history.indirect *= inverse;
    history.moments *= inverse;
#if MOX_MUD_TRAINING_REQUIRED
    history.count = max(diffuseHistoryImage[directPixel].r - 1.0f , 0.0f);
#else
    history.count *= inverse;
#endif
    history.valid = true;
    return history;
}

History reprojectHistory(const uint2 directPixel)
{
    return reprojectHistory(directPixel , positionImage[directPixel].xyz , normalImage[directPixel].xyz);
}

float4 nextMoments(const float3 diffuse , const float3 indirect , const History history)
{
    const float lumD = min(luminance(diffuse) , AI::NKPD::NKPD_VARIANCE_LUM_MAX);
    const float lumI = min(luminance(indirect) , AI::NKPD::NKPD_VARIANCE_LUM_MAX);
    const float4 current = float4(lumD , lumD * lumD , lumI , lumI * lumI);
    if(!history.valid) return current;

    const float alpha = max(1.0f / (history.count + 1.0f) , 1.0f / MAX_HISTORY_FRAMES);
    return lerp(history.moments , current , alpha);
}

float momentsNoise(const float2 moments)
{
    return saturate(sqrt(max(moments.y - moments.x * moments.x , 0.0f)) / (moments.x + 0.01f) * 0.25f);
}

void writeMoments(const uint2 directPixel)
{
    if(pixelCheck[directPixel] != COLOR_PIXEL)
    {
        momentsResult[directPixel] = float4(0.0f , 0.0f , 0.0f , 0.0f);
        return;
    }
    momentsResult[directPixel] = nextMoments(readDiffuse(directPixel) , readIndirect(directPixel) , reprojectHistory(directPixel));
}

// the count of the history that the pixel had BEFORE this frame ( 0 : none )
float readHistoryCount(const uint2 directPixel)
{
    return reprojectHistory(directPixel).count;
}

float3 clampFirefly(const float3 signal , const float2 moments)
{
    const float lum = luminance(signal);
    const float sigma = sqrt(max(moments.y - moments.x * moments.x , 0.0f));
    const float limit = moments.x + 3.0f * sigma + 0.02f;
    return (lum > limit) ? signal * (limit / lum) : signal;
}

// the temporal accumulation of diffuse and indirect : lerp( the history , the signal , 1 / ( count + 1 ) ) , no history : the signal itself .
// ( the history is NOT weakened by the colour : the raw signal is a single noisy sample , its difference with the history is mostly noise ) . count : the one that goes into the history of THIS frame
void accumulateFrom(const History history , inout float3 diffuseResult , inout float3 indirectResult , out float count)
{
    count = 1.0f;
    if(!history.valid) return;

    if(history.count >= 4.0f)   // the moments of a young history are not a measure yet
    {
        diffuseResult = clampFirefly(diffuseResult , history.moments.xy);
        indirectResult = clampFirefly(indirectResult , history.moments.zw);
    }

    count = min(history.count + 1.0f , MAX_HISTORY_FRAMES);
    const float alpha = 1.0f / count;
    diffuseResult = lerp(history.diffuse , diffuseResult , alpha);
    indirectResult = lerp(history.indirect , indirectResult , alpha);
}

void accumulateSignals(const uint2 directPixel , out float3 diffuseResult , out float3 indirectResult , out float count)
{
    diffuseResult = readDiffuse(directPixel);
    indirectResult = readIndirect(directPixel);
    accumulateFrom(reprojectHistory(directPixel) , diffuseResult , indirectResult , count);
}

void readAccumulatedSignals(const uint2 directPixel , out float3 diffuseResult , out float3 indirectResult)
{
    float count;
    accumulateSignals(directPixel , diffuseResult , indirectResult , count);
}

// the count that goes into the history of THIS frame
float nextHistoryCount(const uint2 directPixel)
{
    float3 diffuse , indirect;
    float count;
    accumulateSignals(directPixel , diffuse , indirect , count);
    return count;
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
int2 kernelOffset(const uint i , const uint step){return int2(int(i % KERNEL_WINDOW) - 1 , int(i / KERNEL_WINDOW) - 1) * int(step);}

// the distance between the points of the kernel ( like the step of a-trous ) : the less history the pixel has , the wider . the farther the pixel is , the wider
static const float KERNEL_FAR_DISTANCE = 20.0f;
static const float KERNEL_VERY_FAR_DISTANCE = 60.0f;
static const uint KERNEL_MAX_STEP = 4;
uint kernelStepFromCount(const uint2 id , const float count)
{
    uint step = (count >= 8.0f) ? 1u : ((count >= 3.0f) ? 2u : 3u);
    const float distance = depthImage[id];
    step += (distance > KERNEL_FAR_DISTANCE ? 1u : 0u) + (distance > KERNEL_VERY_FAR_DISTANCE ? 1u : 0u);
    return min(step , KERNEL_MAX_STEP);
}

uint kernelStep(const uint2 id)
{
    return kernelStepFromCount(id , readHistoryCount(id));
}

// the count that goes into the history of THIS frame , from the history that is already reprojected ( same as nextHistoryCount )
float nextCountFromHistory(const History history)
{
    return history.valid ? min(history.count + 1.0f , MAX_HISTORY_FRAMES) : 1.0f;
}

// the weights below this are skipped in the forward of the last layer ( the history of that point is not even read ) , the rest is renormalized
static const float KERNEL_SKIP_WEIGHT = 0.01f;

// the mask of the kernel : the same geometry tests as neighbourMask , the pixel itself is always in
uint kernelMask(const uint2 id , const uint step)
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
        const int2 window = kernelOffset(i , step);
        const int2 position = int2(id) + window;

        if(any(position < int2(0 , 0)) || any(position >= int2(dSize))) continue;
        const uint2 q = uint2(position);

        if(any(window != 0))
        {
            if(pixelCheck[q] != COLOR_PIXEL) continue;
            if(abs(cD - depthImage[q]) / cD > AI::NKPD::NKPD_DEPTH_CUTOFF) continue;
            if(abs(dot(positionImage[q].xyz - cP , cN)) > planeTolerance) continue;
            if(dot(cN , normalImage[q].xyz) < 0.7f) continue;
        }

        mask |= 1u << i;
    }
    return mask;
}

#define MUD_ROW(i) float16_t(data[(i) + 0]) , float16_t(data[(i) + 1]) , float16_t(data[(i) + 2]) , float16_t(data[(i) + 3]) , float16_t(data[(i) + 4]) , float16_t(data[(i) + 5]) , float16_t(data[(i) + 6]) , float16_t(data[(i) + 7]) , float16_t(data[(i) + 8]) , float16_t(data[(i) + 9]) , float16_t(data[(i) + 10]) , float16_t(data[(i) + 11]) , float16_t(data[(i) + 12]) , float16_t(data[(i) + 13]) , float16_t(data[(i) + 14]) , float16_t(data[(i) + 15])

// the signals of one pixel and its history : everything that the 11 numbers of a pixel are made of
struct PixelSignals
{
    float3 diffuse;
    float3 indirect;
    History past;
    float3 prevDiffuse;      // no history : the signal itself
    float3 prevIndirect;
};

PixelSignals readPixelSignals(const uint2 q , const float3 P , const float3 N)
{
    PixelSignals s;
    // the SAME history as the accumulation reads ( the same tests ) : the net judges what is really accumulated
    s.past = reprojectHistory(q , P , N);
    s.diffuse = readDiffuse(q);
    s.indirect = readIndirect(q);
    s.prevDiffuse = s.past.valid ? s.past.diffuse : s.diffuse;
    s.prevIndirect = s.past.valid ? s.past.indirect : s.indirect;
    return s;
}

PixelSignals readPixelSignals(const uint2 q)
{
    return readPixelSignals(q , positionImage[q].xyz , normalImage[q].xyz);
}

// the 11 numbers do not depend on the centre of the window : a neighbour can take them ready
void pixelFeatures(const PixelSignals s , out float f[FEATURE_COUNT])
{
    const float3 cDiffuse = AI::NKPD::compressHDR(s.diffuse);
    const float3 cIndirect = AI::NKPD::compressHDR(s.indirect);
    f[0] = cDiffuse.x;
    f[1] = cDiffuse.y;
    f[2] = cDiffuse.z;
    f[3] = cIndirect.x;
    f[4] = cIndirect.y;
    f[5] = cIndirect.z;
    f[6] = historyDeviation(s.diffuse , s.prevDiffuse , s.past.valid);
    f[7] = historyDeviation(s.indirect , s.prevIndirect , s.past.valid);

    const float4 moments = nextMoments(s.diffuse , s.indirect , s.past);
    f[8] = momentsNoise(moments.xy);
    f[9] = momentsNoise(moments.zw);
    f[10] = s.past.valid ? min(s.past.count + 1.0f , INPUT_HISTORY_FRAMES) / INPUT_HISTORY_FRAMES : 0.0f;
}

// the 13 numbers of the centre
void centreFeatures(const uint2 id , const PixelSignals s , out float f[INPUT_COUNT - CENTER_OFFSET])
{
    const uint2 dSize = directSize();
    const float3 cN = normalImage[id].xyz;
    const float cD = depthImage[id];

    float minNormalDot = 1.0f;
    float maxDepthJump = 0.0f;
    static const int2 edgeOffsets[4] = { int2(1 , 0) , int2(-1 , 0) , int2(0 , 1) , int2(0 , -1) };
    [unroll]
    for(uint e = 0 ; e < 4 ; e++)
    {
        const uint2 edgePixel = uint2(clamp(int2(id) + edgeOffsets[e] , int2(0 , 0) , int2(dSize) - 1));
        if(pixelCheck[edgePixel] != COLOR_PIXEL)
        {
            minNormalDot = 0.0f;
            maxDepthJump = 1.0f;
            continue;
        }
        minNormalDot = min(minNormalDot , saturate(dot(cN , normalImage[edgePixel].xyz)));
        maxDepthJump = max(maxDepthJump , saturate(abs(depthImage[edgePixel] - cD) / max(cD , 1e-4f) / 0.1f));
    }

    const float motionLength = length(motionVector[id] * float2(dSize));
    const float3 prevDiffuseCompressed = AI::NKPD::compressHDR(s.prevDiffuse);
    const float3 prevIndirectCompressed = AI::NKPD::compressHDR(s.prevIndirect);

    f[0] = prevDiffuseCompressed.x;
    f[1] = prevDiffuseCompressed.y;
    f[2] = prevDiffuseCompressed.z;
    f[3] = prevIndirectCompressed.x;
    f[4] = prevIndirectCompressed.y;
    f[5] = prevIndirectCompressed.z;
    f[6] = saturate(min(AI::NKPD::relMSE(s.diffuse , s.prevDiffuse) , 4.0f) * 0.25f);
    f[7] = saturate(min(AI::NKPD::relMSE(s.indirect , s.prevIndirect) , 4.0f) * 0.25f);
    f[8] = 1.0f - minNormalDot;   // the edge strength by the normals : 0 = the plane , 1 = the sharp corner / the silhouette
    f[9] = maxDepthJump;          // the edge strength by the depth
    f[10] = log2(1.0f + motionLength) / log2(1.0f + 32.0f);
    f[11] = saturate(log2(1.0f + cD) / log2(1.0f + 100.0f));
    f[12] = saturate(log2(1.0f + luminance(s.diffuse)) / log2(1.0f + 64.0f));
}

// the input of the first layer for ONE pixel without the help of the group ( the backward pass )
bool fillFirstLayerVector(const uint2 id , out Coop112 firstLayerVector , out uint validMask)
{
    firstLayerVector = coop::splat112(float16_t(0.0f));
    validMask = neighbourMask(id);
    if(validMask == 0u) return false;

    float data[INPUT_COUNT] = (float[INPUT_COUNT])0;
    PixelSignals centre = (PixelSignals)0;

    [unroll]
    for(uint i = 0 ; i < PIXEL_COUNT ; i++)
    {
        if((validMask & (1u << i)) == 0u) continue;
        const PixelSignals s = readPixelSignals(uint2(int2(id) + int2(int(i % WINDOW) - 1 , int(i / WINDOW) - 1)));
        if(i == 4u) centre = s;

        float f[FEATURE_COUNT];
        pixelFeatures(s , f);
        [unroll]
        for(uint k = 0 ; k < FEATURE_COUNT ; k++) data[i * FEATURE_COUNT + k] = f[k];
    }

    float c[INPUT_COUNT - CENTER_OFFSET];
    centreFeatures(id , centre , c);
    [unroll]
    for(uint n = 0 ; n < INPUT_COUNT - CENTER_OFFSET ; n++) data[CENTER_OFFSET + n] = c[n];

    firstLayerVector = coop::construct112(MUD_ROW(0) , MUD_ROW(16) , MUD_ROW(32) , MUD_ROW(48) , MUD_ROW(64) , MUD_ROW(80) , MUD_ROW(96));
    return true;
}
#undef MUD_ROW

}
}

#endif
