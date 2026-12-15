#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_LICHEN_INCLUDED 0
#include "../../include/moxSourceCluster/Lichen.hlsl"
#define MOX_SCENE_BUFFERS_INCLUDED 1
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"

float3 ScreenToViewDirection(float2 ndc , float4x4 invProj){
    float4 viewSpacePos = mul(invProj , float4(ndc , 1.0f , 1.0f));
    viewSpacePos /= viewSpacePos.w;
    return normalize(viewSpacePos.xyz);
}

float4 computePlane(float3 p0 , float3 p1 , float3 p2){
    float3 v1 = p1 - p0;
    float3 v2 = p2 - p0;
    float3 normal = normalize(cross(v1 , v2));
    float d = -dot(normal , p0);
    return float4(normal ,d);
}

struct TileFrustum{
    float4 planes[4];
};

TileFrustum buildTileFrustum(float4x4 invProj){
    float2 tileMinNDC = float2(-1.0f , -1.0f);
    float2 tileMaxNDC = float2(1.0f , 1.0f);

    float3 corners[4];
    corners[0] = ScreenToViewDirection(float2(tileMinNDC.x, tileMinNDC.y), invProj);
    corners[1] = ScreenToViewDirection(float2(tileMaxNDC.x, tileMinNDC.y), invProj);
    corners[2] = ScreenToViewDirection(float2(tileMaxNDC.x, tileMaxNDC.y), invProj);
    corners[3] = ScreenToViewDirection(float2(tileMinNDC.x, tileMaxNDC.y), invProj);

    TileFrustum frustum;
    // каждая плоскость строится через ДВА соседних угла и начало координат (позиция камеры в view space = 0,0,0)
    frustum.planes[0] = computePlane(float3(0,0,0), corners[0], corners[3]);   // левая грань
    frustum.planes[1] = computePlane(float3(0,0,0), corners[2], corners[1]);   // правая грань
    frustum.planes[2] = computePlane(float3(0,0,0), corners[1], corners[0]);   // нижняя грань ( corners[0..1] - нижний край тайла )
    frustum.planes[3] = computePlane(float3(0,0,0), corners[3], corners[2]);   // верхняя грань ( corners[2..3] - верхний край тайла )
    return frustum;
}


bool inFrustum(const float3 P , const float r)
{
    // cullView : the view of the culling camera ( frozen by F ) , viewOnly is the real one
    const float3 viewPos = mul(generalBuffer.cullView , float4(P , 1.0f)).xyz;
    static TileFrustum frustum = buildTileFrustum(generalBuffer.inverseProj);

    [unroll]
    for(uint i = 0 ; i < 4 ; i++)
    {
        float distance = dot(frustum.planes[i].xyz, viewPos) + frustum.planes[i].w;
        if (distance < -r)
            return false;
    }

    return true;
}

[shader("compute")]
[numthreads(64 , 1 , 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if(id.x == 0u)
    {
        Lichen::generalBuffer[0].requestedCount = 0u;
        Lichen::indirectBuffer[0] = 0u;
    }

    if(id.x >= Lichen::generalBuffer[0].probeCount * Lichen::generalBuffer[0].probeCount) return;

    const Lichen::Probe probe = Lichen::probeBuffer[id.x];
    if(probe.flag == MOX_LICHEN_PROBE_DEAD_FLAG) return;
    if(!features.resetLichen && length(generalBuffer.playerPosition - probe.position) < MOX_LICHEN_MIN_DISTANCE) return;

    // is out of the screen
    // probe radius is 0.5f probably

    if(!features.resetLichen && inFrustum(probe.position , 1.7f)) return; // we dont want to use such probe that is on the screen rn 

    Lichen::probeBuffer[id.x].flag = MOX_LICHEN_PROBE_DEAD_FLAG;

    int previous;
    InterlockedCompareExchange(Lichen::hashBuffer[Lichen::getHashIndex(probe.position)] , int(id.x) , -1 , previous);

    uint slot;
    InterlockedAdd(Lichen::generalBuffer[0].freeCount , 1 , slot);
    Lichen::freeBuffer[slot] = id.x;
}