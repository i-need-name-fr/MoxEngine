#pragma once
// #include "../../include/moxSourceCluster/HRC.hlsl"
#if defined(MOX_HRC_INCLUDED) && MOX_HRC_INCLUDED >= 0 && defined(MOX_SHADER_STRUCTURES)
// HRC : Hashed Reservoir Caching
namespace HRC
{
[[vk::binding(0 , MOX_HRC_INCLUDED)]] RWStructuredBuffer<ReservoirRSP> HRCReservoirBuffer;

#define MOX_HRC_VALID_HISTORY 4u
#define MOX_HRC_MAX_HISTORY 64u

#define MOX_HRC_WEIGHT_MIN 0.25f      // the floor of the frac and direction weights , so the blend is never 0
#define MOX_HRC_FAST_ALPHA 0.2f       // the speed of the fast average : higher = reacts quicker , but the noise gets through
#define MOX_HRC_WIN_ALPHA_MIN 0.7f   // lerp of the winner at M = 0
#define MOX_HRC_WIN_ALPHA_MAX 0.9f    // lerp of the winner at M = MAX_M

// askHRC returns float3 as a radiance

/*

ask HRC will read only one single key , no spatial , since its 

*/

uint getHRCIndex(const float3 P , const float3 D)
{
    const int3 T = int3(MOX_HRC_GRID_X , MOX_HRC_GRID_Y , MOX_HRC_GRID_Z);
    int3 id = int3(floor(P / MOX_HRC_GRID_SIZE)) % T;

    if(id.x < 0) id.x += T.x;
    if(id.y < 0) id.y += T.y;
    if(id.z < 0) id.z += T.z;

    const uint octant = (D.x < 0.0f ? 1u : 0u) | (D.y < 0.0f ? 2u : 0u) | (D.z < 0.0f ? 4u : 0u);
    const uint cell = uint(id.x + T.x * (id.y + T.y * id.z));

    return cell * 8u + octant;
}

bool askValidHRCAt(const ReservoirRSP res)
{
    return res.M >= MOX_HRC_VALID_HISTORY;
}

float3 askHRC(const float3 P , const float3 D)
{

    ReservoirRSP res = HRCReservoirBuffer[getHRCIndex(P , D)];
    if(!askValidHRCAt(res)) return float3(0.0f , 0.0f , 0.0f);

    float weight = saturate(dot(D , res.getDirection()));
    return res.radiance.xyz * weight;
}


#define MOX_HRC_JACOBIAN_MIN 0.25f
#define MOX_HRC_JACOBIAN_MAX 4.0f

void writeHRC(inout uint seed , const float3 radiance , const float3 P , const float3 D , const float3 X1 , const float3 N1)
{
    float3 dir = D;
    float jacobian = 1.0f;

    if(any(N1 != 0.0f))
    {
        const float3 center = (floor(P / MOX_HRC_GRID_SIZE) + 0.5f) * MOX_HRC_GRID_SIZE;
        const float3 toP = P - X1;
        const float3 toCenter = center - X1;
        const float distP2 = dot(toP , toP);
        const float distC2 = dot(toCenter , toCenter);
        const float cosP = abs(dot(N1 , toP)) * rsqrt(max(distP2 , 1e-8f));
        const float cosC = abs(dot(N1 , toCenter)) * rsqrt(max(distC2 , 1e-8f));

        jacobian = (cosC * distP2) / max(cosP * distC2 , 1e-20f);
        // a hit too close to the cell looks too different from its different points
        if(!(jacobian >= MOX_HRC_JACOBIAN_MIN && jacobian <= MOX_HRC_JACOBIAN_MAX)) return;

        dir = -toCenter * rsqrt(max(distC2 , 1e-8f));
    }

    const uint id = getHRCIndex(P , D);
    ReservoirRSP res = HRCReservoirBuffer[id];

    if(res.M == 0u)
    {
        res.radiance = float4(radiance , 1.0f);
        res.M = 1u;
        res.W = 1.0f / float(MOX_RESTIR_MAX_M);
        res.weightSum = luminance(radiance);
        res.storeDir(dir);
        HRCReservoirBuffer[id] = res;
        return;
    }

    const float lumOld = luminance(res.radiance.xyz);
    float3 candidate = radiance;
    float lumNew = luminance(candidate);

    if(res.M >= MOX_RSP_OUTLIER_MIN_M)
    {
        const float maxLum = lumOld * MOX_RSP_OUTLIER_K + MOX_RSP_OUTLIER_ADD;
        if(lumNew > maxLum) candidate *= maxLum / max(lumNew , 1e-4f);
        lumNew = min(lumNew , maxLum);
    }

    const float3 cellFrac = frac(P / MOX_HRC_GRID_SIZE) - 0.5f;
    const float fracW = lerp(MOX_HRC_WEIGHT_MIN , 1.0f , saturate(1.0f - length(cellFrac) * 1.1547f));
    const float dirW = lerp(MOX_HRC_WEIGHT_MIN , 1.0f , saturate(dot(dir , res.getDirection()) * 0.5f + 0.5f));

    res.weightSum = lerp(res.weightSum , lumNew , MOX_HRC_FAST_ALPHA);
    const float d = saturate(abs(res.weightSum - lumOld) / (res.weightSum + lumOld + 0.01f));

    const bool won = d * fracW * dirW > rand(seed) * res.W;

    if(won)
    {
        const float alpha = lerp(MOX_HRC_WIN_ALPHA_MIN , MOX_HRC_WIN_ALPHA_MAX , res.W);
        res.radiance.xyz = lerp(res.radiance.xyz , candidate , alpha);
        res.storeDir(dir);
        res.M = min(res.M , MOX_HRC_VALID_HISTORY);         // the cache stays valid , the color is already mostly new
    }
    else
    {
        // a usual biased EMA , the weights make it softer for the bad candidates , but never 0
        const float alpha = max(0.5f / float(res.M + 1u) , MOX_RSP_MIN_HISTORY) * fracW * dirW;
        res.radiance.xyz = lerp(res.radiance.xyz , candidate , alpha);
        res.M = min(res.M + 1u , MOX_RESTIR_MAX_M);
    }
    res.W = saturate(float(res.M) / float(MOX_RESTIR_MAX_M));

    HRCReservoirBuffer[id] = res;
}

}
#endif
