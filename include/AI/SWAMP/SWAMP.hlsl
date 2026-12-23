#pragma once
// #include "../../include/AI/SWAMP/SWAMP.hlsl"
// #define MOX_SWAMP_INCLUDED <set> before the include : the bindings are in the order of SWAMP.smox

#if defined(MOX_SWAMP_INCLUDED) && MOX_SWAMP_INCLUDED >= 0ul && defined(MOX_SHADER_STRUCTURES)

namespace AI
{
namespace SWAMP
{
[[vk::binding(  0   ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<AI::SWAMP::GeneralInfo> SWAMPGeneral;
[[vk::binding(  1   ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<AI::SWAMP::Cascade> SWAMPCascade;            // width , height , offset of every slot
[[vk::binding(  2   ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<AI::SWAMP::Weights> SWAMPTranslation;        // z of all the slots : SWAMPTranslation[cascade.offset + y * cascade.width + x]
[[vk::binding(  3   ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<AI::SWAMP::OutputWeights> SWAMPOutput;       // the features and the alpha of every full resolution pixel : SWAMPOutput[y * width + x]

// down1
[[vk::binding(  4   ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<float> down1GradBuffer;
[[vk::binding(  5   ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<float> down1WeightBuffer;
[[vk::binding(  6   ,   MOX_SWAMP_INCLUDED  )]] ConstantBuffer<AI::OffsetData> down1OffsetBuffer;
[[vk::binding(  7   ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<float> down1StagingGradBuffer;
[[vk::binding(  8   ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<float> down1StagingWeightBuffer;
[[vk::binding(  9   ,   MOX_SWAMP_INCLUDED  )]] ConstantBuffer<AI::ptrData> down1PtrBuffer;
[[vk::binding(  10  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<AI::Parameter> down1ParamBuffer;

// down2
[[vk::binding(  11  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<float> down2GradBuffer;
[[vk::binding(  12  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<float> down2WeightBuffer;
[[vk::binding(  13  ,   MOX_SWAMP_INCLUDED  )]] ConstantBuffer<AI::OffsetData> down2OffsetBuffer;
[[vk::binding(  14  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<float> down2StagingGradBuffer;
[[vk::binding(  15  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<float> down2StagingWeightBuffer;
[[vk::binding(  16  ,   MOX_SWAMP_INCLUDED  )]] ConstantBuffer<AI::ptrData> down2PtrBuffer;
[[vk::binding(  17  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<AI::Parameter> down2ParamBuffer;

// down3
[[vk::binding(  18  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<float> down3GradBuffer;
[[vk::binding(  19  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<float> down3WeightBuffer;
[[vk::binding(  20  ,   MOX_SWAMP_INCLUDED  )]] ConstantBuffer<AI::OffsetData> down3OffsetBuffer;
[[vk::binding(  21  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<float> down3StagingGradBuffer;
[[vk::binding(  22  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<float> down3StagingWeightBuffer;
[[vk::binding(  23  ,   MOX_SWAMP_INCLUDED  )]] ConstantBuffer<AI::ptrData> down3PtrBuffer;
[[vk::binding(  24  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<AI::Parameter> down3ParamBuffer;

// up1
[[vk::binding(  25  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<float> up1GradBuffer;
[[vk::binding(  26  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<float> up1WeightBuffer;
[[vk::binding(  27  ,   MOX_SWAMP_INCLUDED  )]] ConstantBuffer<AI::OffsetData> up1OffsetBuffer;
[[vk::binding(  28  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<float> up1StagingGradBuffer;
[[vk::binding(  29  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<float> up1StagingWeightBuffer;
[[vk::binding(  30  ,   MOX_SWAMP_INCLUDED  )]] ConstantBuffer<AI::ptrData> up1PtrBuffer;
[[vk::binding(  31  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<AI::Parameter> up1ParamBuffer;

// up2
[[vk::binding(  32  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<float> up2GradBuffer;
[[vk::binding(  33  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<float> up2WeightBuffer;
[[vk::binding(  34  ,   MOX_SWAMP_INCLUDED  )]] ConstantBuffer<AI::OffsetData> up2OffsetBuffer;
[[vk::binding(  35  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<float> up2StagingGradBuffer;
[[vk::binding(  36  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<float> up2StagingWeightBuffer;
[[vk::binding(  37  ,   MOX_SWAMP_INCLUDED  )]] ConstantBuffer<AI::ptrData> up2PtrBuffer;
[[vk::binding(  38  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<AI::Parameter> up2ParamBuffer;

// up3
[[vk::binding(  39  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<float> up3GradBuffer;
[[vk::binding(  40  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<float> up3WeightBuffer;
[[vk::binding(  41  ,   MOX_SWAMP_INCLUDED  )]] ConstantBuffer<AI::OffsetData> up3OffsetBuffer;
[[vk::binding(  42  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<float> up3StagingGradBuffer;
[[vk::binding(  43  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<float> up3StagingWeightBuffer;
[[vk::binding(  44  ,   MOX_SWAMP_INCLUDED  )]] ConstantBuffer<AI::ptrData> up3PtrBuffer;
[[vk::binding(  45  ,   MOX_SWAMP_INCLUDED  )]] RWStructuredBuffer<AI::Parameter> up3ParamBuffer;

// the temporal accumulation WITHOUT the spatial ( ping pong ) , rgb : the signal , a : the length of the history
[[vk::image_format("rgba16f")]]
[[vk::binding(  46  ,   MOX_SWAMP_INCLUDED  )]] RWTexture2D<float4> accumDiffuse;
[[vk::image_format("rgba16f")]]
[[vk::binding(  47  ,   MOX_SWAMP_INCLUDED  )]] RWTexture2D<float4> prevAccumDiffuse;
[[vk::image_format("rgba16f")]]
[[vk::binding(  48  ,   MOX_SWAMP_INCLUDED  )]] RWTexture2D<float4> accumIndirect;
[[vk::image_format("rgba16f")]]
[[vk::binding(  49  ,   MOX_SWAMP_INCLUDED  )]] RWTexture2D<float4> prevAccumIndirect;
// the moments of the luminance ( ping pong ) : x = mean , y = mean^2 . variance = y - x * x
[[vk::image_format("rg32f")]]
[[vk::binding(  50  ,   MOX_SWAMP_INCLUDED  )]] RWTexture2D<float2> diffuseVariance;
[[vk::image_format("rg32f")]]
[[vk::binding(  51  ,   MOX_SWAMP_INCLUDED  )]] RWTexture2D<float2> prevDiffuseVariance;
[[vk::image_format("rg32f")]]
[[vk::binding(  52  ,   MOX_SWAMP_INCLUDED  )]] RWTexture2D<float2> indirectVariance;
[[vk::image_format("rg32f")]]
[[vk::binding(  53  ,   MOX_SWAMP_INCLUDED  )]] RWTexture2D<float2> prevIndirectVariance;
// the output of SWAMP after the spatial ( ping pong )
[[vk::image_format("rgba16f")]]
[[vk::binding(  54  ,   MOX_SWAMP_INCLUDED  )]] RWTexture2D<float4> diffuseResult;
[[vk::image_format("rgba16f")]]
[[vk::binding(  55  ,   MOX_SWAMP_INCLUDED  )]] RWTexture2D<float4> prevDiffuseResult;
[[vk::image_format("rgba16f")]]
[[vk::binding(  56  ,   MOX_SWAMP_INCLUDED  )]] RWTexture2D<float4> indirectResult;
[[vk::image_format("rgba16f")]]
[[vk::binding(  57  ,   MOX_SWAMP_INCLUDED  )]] RWTexture2D<float4> prevIndirectResult;

static const int F16 = 0;
static const int LAYOUT_ROW_MAJOR = 0;
static const int LAYOUT_COLUMN_MAJOR = 1;
static const int LAYOUT_INFERENCING_OPTIMAL = 2;
static const int LAYOUT_TRAINING_OPTIMAL = 3;

static const float LEAKY_SLOPE = 0.01f;

// the layout of the net
static const uint INPUT_COUNT = 24;     // the features of one pixel ( down1 is 1 x 1 )
static const uint HIDDEN_COUNT = 8;     // the neurons of every hidden layer
static const uint WINDOW = 3;           // the window of the layers after down1
static const uint OUTPUT_COUNT = 16;    // up3 : 4 features diffuse , 4 features indirect , 2 alpha , 6 free
static const uint FEATURE_COUNT = 4;    // the features of one signal

static const uint POOL = 4;

#define MOX_SWAMP_MAX_ACCUMULATED_FRAMES 32u
struct Blob { uint data[1 << 20]; };
typedef vk::BufferPointer<Blob , 64> BufPtr;

uint outputIndex(const uint2 pixel)
{
    return pixel.y * SWAMPGeneral[0].width + pixel.x;
}

float featureWeight(const float4 a , const float4 b)
{
    const float4 d = a - b;
    return exp(-dot(d , d));
}

// the variance from the moments
float momentsVariance(const float2 moments)
{
    return max(moments.y - moments.x * moments.x , 0.0f);
}

// the relative difference of two luminances : [-1 , 1]
float relativeDifference(const float a , const float b)
{
    return (a - b) / (a + b + 1e-4f);
}

void accumulateSlot(const uint slot , const int2 pixel , const float weight , inout float sum[8])
{
    const Cascade c = SWAMPCascade[slot];
    const uint2 p = uint2(clamp(pixel , int2(0 , 0) , int2(int(c.width) - 1 , int(c.height) - 1)));
    Weights w = SWAMPTranslation[c.offset + p.y * c.width + p.x];
    float h[8];
    w.getZ(h);
    [unroll]
    for(uint i = 0 ; i < 8 ; i++) sum[i] += weight * (h[i] > 0.0f ? h[i] : LEAKY_SLOPE * h[i]);
}

static const uint POOL_AREA = POOL * POOL;

void readDownscale(const int2 pixel , const uint layer , out float h[8])
{
    float sum[8] = (float[8])0;
    const Cascade current = SWAMPCascade[layer];
    const Cascade source = SWAMPCascade[layer - 1u];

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

// UPSCALE : the slot layer - 1 is SMALLER ( POOL x ) . the pixel of the layer reads the 4 pixels of the small one around its centre , bilinear
void readUpscale(const int2 pixel , const uint layer , out float h[8])
{
    float sum[8] = (float[8])0;
    const Cascade current = SWAMPCascade[layer];
    const Cascade source = SWAMPCascade[layer - 1u];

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
}
}

#endif
