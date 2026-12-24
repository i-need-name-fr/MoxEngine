#pragma once
// the history of the temporal pass , bilinear : the same code for the forward ( ProcessOutputLayer.hlsl ) and for the backward pass ( the gradient of alpha )
// #include "../../include/AI/SWAMP/SWAMPHistory.hlsl" AFTER checkDisocclusion of the shader

// position : where the pixel was in the last frame , in the pixels of the full resolution ( an integer is the centre of a pixel )
bool reprojectPosition(const uint2 pixel , out float2 position)
{
    const float2 size = float2(directSize());
    const float2 prevUV = (float2(pixel) + 0.5f) / size + motionVector[pixel];
    position = prevUV * size - 0.5f;
    return all(prevUV >= 0.0f) && all(prevUV <= 1.0f);
}

// diffuse , indirect : rgb the accumulated signal , a the length of the history . the 4 pixels around the position , only the ones of the same surface .
// both have the full resolution : the taps , the weights and the check of the surface are one for both
void readHistory(const uint2 pixel , const float2 position , const bool hasHistory , out float4 diffuse , out float4 indirect)
{
    diffuse = 0.0f;
    indirect = 0.0f;
    if(!hasHistory) return;

    const int2 size = int2(directSize());
    const float2 base = floor(position);
    const float2 fraction = position - base;

    float weightSum = 0.0f;
    [unroll]
    for(int i = 0 ; i < 4 ; i++)
    {
        const int2 offset = int2(i & 1 , i >> 1);
        const float weight = (offset.x == 0 ? 1.0f - fraction.x : fraction.x) * (offset.y == 0 ? 1.0f - fraction.y : fraction.y);
        const int2 tap = clamp(int2(base) + offset , int2(0 , 0) , size - 1);

        if(weight <= 0.0f || !checkDisocclusion(pixel , uint2(tap))) continue;

        diffuse += AI::SWAMP::prevDiffuseResult[tap] * weight;
        indirect += AI::SWAMP::prevIndirectResult[tap] * weight;
        weightSum += weight;
    }

    if(weightSum < 1e-4f)
    {
        diffuse = 0.0f;
        indirect = 0.0f;
        return;
    }
    diffuse /= weightSum;
    indirect /= weightSum;
}
