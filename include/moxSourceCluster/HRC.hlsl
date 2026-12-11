#pragma once
// #include "../../include/moxSourceCluster/HRC.hlsl"
#if defined(MOX_HRC_INCLUDED) && MOX_HRC_INCLUDED >= 0 && defined(MOX_SHADER_STRUCTURES)
// HRC : Hashed Reservoir Caching
namespace HRC
{
[[vk::binding(0 , MOX_HRC_INCLUDED)]] RWStructuredBuffer<ReservoirRSP> HRCReservoirBuffer;

#define MOX_HRC_VALID_HISTORY 16u
#define MOX_HRC_MAX_HISTORY 64u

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
    ReservoirRSP can = (ReservoirRSP)0;
    can.radiance = float4(radiance , 1.0f);
    can.M = 1;
    can.storeDir(dir);
    const float w = luminance(radiance) * jacobian;
    res.update2(can , w , 0.5f , rand(seed));
    HRCReservoirBuffer[id] = res;
}

}
#endif
