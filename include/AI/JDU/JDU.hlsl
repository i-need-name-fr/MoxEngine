#pragma once
// #include "../../include/AI/JDU/JDU.hlsl"

#if defined(MOX_JDU_INCLUDED) && MOX_JDU_INCLUDED >= 0ul && defined(MOX_SHADER_STRUCTURES) && defined(MOX_NKPD_INCLUDED)

namespace AI
{
namespace JDU
{
[[vk::binding(  0   ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<AI::NKPD::GeneralData> JDUGeneral;

// the net : 272 -> 128 -> 128 -> 16 . the input layer : 272 -> 128 ( 16 neighbours x 16 numbers + 16 numbers of the centre )
[[vk::binding(  1   ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> inputGradBuffer;
[[vk::binding(  2   ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> inputWeightBuffer;
[[vk::binding(  3   ,   MOX_JDU_INCLUDED    )]] ConstantBuffer<AI::OffsetData> inputOffsetBuffer;
[[vk::binding(  4   ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> inputStagingGradBuffer;
[[vk::binding(  5   ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> inputStagingWeightBuffer;
[[vk::binding(  6   ,   MOX_JDU_INCLUDED    )]] ConstantBuffer<AI::ptrData> inputPtrBuffer;
[[vk::binding(  7   ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<AI::Parameter> inputParamBuffer;

// the hidden layer : 64 -> 64
[[vk::binding(  8   ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> hiddenGradBuffer;
[[vk::binding(  9   ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> hiddenWeightBuffer;
[[vk::binding(  10  ,   MOX_JDU_INCLUDED    )]] ConstantBuffer<AI::OffsetData> hiddenOffsetBuffer;
[[vk::binding(  11  ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> hiddenStagingGradBuffer;
[[vk::binding(  12  ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> hiddenStagingWeightBuffer;
[[vk::binding(  13  ,   MOX_JDU_INCLUDED    )]] ConstantBuffer<AI::ptrData> hiddenPtrBuffer;
[[vk::binding(  14  ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<AI::Parameter> hiddenParamBuffer;

// the output layer : 64 -> 16 ( one weight per neighbour )
[[vk::binding(  15  ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> outputGradBuffer;
[[vk::binding(  16  ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> outputWeightBuffer;
[[vk::binding(  17  ,   MOX_JDU_INCLUDED    )]] ConstantBuffer<AI::OffsetData> outputOffsetBuffer;
[[vk::binding(  18  ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> outputStagingGradBuffer;
[[vk::binding(  19  ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<float> outputStagingWeightBuffer;
[[vk::binding(  20  ,   MOX_JDU_INCLUDED    )]] ConstantBuffer<AI::ptrData> outputPtrBuffer;
[[vk::binding(  21  ,   MOX_JDU_INCLUDED    )]] RWStructuredBuffer<AI::Parameter> outputParamBuffer;

[[vk::image_format("rgba16f")]]
[[vk::binding(  22  ,   MOX_JDU_INCLUDED    )]] RWTexture2D<float4> indirectPool;       // the current frame ( ping pong : variancePool_[frameIndex % 2] )
[[vk::image_format("rgba16f")]]
[[vk::binding(  23  ,   MOX_JDU_INCLUDED    )]] RWTexture2D<float4> prevIndirectPool;   // the previous frame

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


}
}

#endif