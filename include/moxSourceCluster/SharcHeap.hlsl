#pragma once
// #include "../../include/moxSourceCluster/SharcHeap.hlsl"
#if defined(MOX_SHARC_HEAP_INCLUDED) && MOX_SHARC_HEAP_INCLUDED >= 0 && defined(MOX_SHADER_STRUCTURES)
namespace Sharc
{
// the TEST switch : 0 - the cache gives the radiance as it is ( without the factor W of the reservoir ) , the same for RayGen and for SHaRCPass
static const bool SHARC_APPLY_W = false;

[[vk::binding(    1   ,     MOX_SHARC_HEAP_INCLUDED     )]] RWStructuredBuffer<Sharc::TableInfo> tableInfoBuffer;
[[vk::binding(    0   ,     MOX_SHARC_HEAP_INCLUDED     )]] RWStructuredBuffer<Sharc::Reservoir> tableBuffer;


uint getIndex(const float3 P , const float3 N , const float d)
{
    uint index = 0;
    [loop]
    for(int i = MOX_SHARC_LAYER_COUNT - 1 ; i >= 0 ; i--)
    {
        if(d >= tableInfoBuffer[i].minDistance)
        {
            index = (uint)i;
            break;
        }
    }

    const Sharc::TableInfo info = tableInfoBuffer[index];

    const int3 cell = (int3)floor(P / info.cellSize);
    const uint3 id = (uint3)(cell & (int)(info.T - 1));

    const uint normalID = (N.z > 0.0f ? 4u : 0u) | (N.y > 0.0f ? 2u : 0u) | (N.x > 0.0f ? 1u : 0u);

    const uint cellID = (id.z * info.T + id.y) * info.T + id.x;
    return info.offset + cellID * 8u + normalID;      // offset is the first entry of the layer , 8 slots per cell
}

float3 getGradRadiance(const float3 P , const float3 N , const float d)
{
    uint index = 0;
    [loop]
    for(int i = MOX_SHARC_LAYER_COUNT - 1 ; i >= 0 ; i--)
    {
        if(d >= tableInfoBuffer[i].minDistance)
        {
            index = (uint)i;
            break;
        }
    }

    const Sharc::TableInfo info = tableInfoBuffer[index];
    const uint T = info.T;

    const float3 q = P / info.cellSize;
    const float3 base = floor(q);
    const int3 cell = (int3)base;                  
    const float3 f = q - base;                    

    const uint normalID = (N.z > 0.0f ? 4u : 0u) | (N.y > 0.0f ? 2u : 0u) | (N.x > 0.0f ? 1u : 0u);
    float3 radiance = 0.0f;
    float weightSum = 0.0f;
    [unroll] for(int z = 0 ; z < 2 ; z++)
    [unroll] for(int y = 0 ; y < 2 ; y++)
    [unroll] for(int x = 0 ; x < 2 ; x++)
    {
        const uint3 corner = (uint3)((cell + int3(x , y , z)) & (int)(T - 1u));
        const float3 weights = lerp(1.0f - f , f , float3(x , y , z));
        const uint cellID = (corner.z * T + corner.y) * T + corner.x;
        const Sharc::Reservoir slotData = tableBuffer[cellID * 8u + normalID + info.offset];
        // an empty slot has no light yet
        if(slotData.valid == 0u) continue;
        const float w = weights.x * weights.y * weights.z / float(info.cellSize);
        const float3 pRad = w * slotData.radiance.xyz * (SHARC_APPLY_W ? slotData.W : 1.0f);
        radiance += pRad;
        weightSum += w;
    }

    return (weightSum > 1e-5f) ? radiance / weightSum : 0.0f;
}

#if defined(MOX_SCENE_BUFFERS_INCLUDED) && defined(MOX_SHADER_STRUCTURES)

struct RecordData
{
    float3 radiance;
    float3 P;
    float3 N;
    float distance;
    uint seed;
};

static const float SHARC_MAX_RADIANCE = 50.0f;

// the light of the cache at the point of a hit , WITHOUT the albedo ( the caller multiplies it : the same as the result of computeDiffuseLightAt , which is multiplied by saveAlbedo at the end )
float3 askSHaRC(const float3 P , const float3 N , const float metallic)
{
    const float3 cached = getGradRadiance(P , N , length(generalBuffer.playerPosition - P)) * (1.0f - metallic);
    return all(isfinite(cached)) ? min(cached , float3(SHARC_MAX_RADIANCE , SHARC_MAX_RADIANCE , SHARC_MAX_RADIANCE)) : float3(0.0f , 0.0f , 0.0f);
}

void recordSHaRC(RecordData info)
{
#if MOX_SHARC_INDIRECT_WRITE

    // the cache is the source of the indirect light : there is nothing new to write ( and writing the slot back as it was would erase the update of another thread )
    [branch] if(features.SHaRC) return;

    const float d = length(info.P - generalBuffer.playerPosition);
    uint index = getIndex(info.P , info.N , d);

    Sharc::Reservoir a = (Sharc::Reservoir)0;
    a.valid = 1u;
    a.M = 1u;
    a.radiance = float4(min(info.radiance , float3(SHARC_MAX_RADIANCE , SHARC_MAX_RADIANCE , SHARC_MAX_RADIANCE)) , info.distance);
    const float p_hat = luminance(a.radiance.xyz);
    if(!isfinite(p_hat) || !isfinite(info.distance)) return;
    a.weightSum = p_hat;
    a.W = (p_hat > 1e-6f) ? 1.0f : 0.0f;

    Sharc::Reservoir r = Sharc::tableBuffer[index];
    if(!all(isfinite(r.radiance)) || !isfinite(r.weightSum)) r = (Sharc::Reservoir)0;
    r.update(a , p_hat , 1.0f , rand(info.seed));

    const float lum = luminance(r.radiance.xyz);
    r.W = (lum > 1e-6f) ? r.weightSum / (float(r.M) * lum) : 0.0f;
    if(!isfinite(r.W)) r.W = 0.0f;

    Sharc::tableBuffer[index] = r;

#else

    const float d = length(info.P - generalBuffer.playerPosition);
    uint index = getIndex(info.P , info.N , d);
    Sharc::Reservoir a = (Sharc::Reservoir)0;
    a.valid = 1u;
    a.M = 1u;
    a.radiance = float4(min(info.radiance , float3(SHARC_MAX_RADIANCE , SHARC_MAX_RADIANCE , SHARC_MAX_RADIANCE)) , info.distance);
    const float p_hat = luminance(a.radiance.xyz);
    if(!isfinite(p_hat) || !isfinite(info.distance)) return;
    a.weightSum = p_hat;
    a.W = (p_hat > 1e-6f) ? 1.0f : 0.0f;

    Sharc::Reservoir r = Sharc::tableBuffer[index];
    if(!all(isfinite(r.radiance)) || !isfinite(r.weightSum)) r = (Sharc::Reservoir)0;
    r.update(a , p_hat , 1.0f , rand(info.seed));

    const float lum = luminance(r.radiance.xyz);
    r.W = (lum > 1e-6f) ? r.weightSum / (float(r.M) * lum) : 0.0f;
    if(!isfinite(r.W)) r.W = 0.0f;
    Sharc::tableBuffer[index] = r;

#endif
}

#endif
}
#endif
