#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_IMAGES_INCLUDED 0
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#define MOX_SCENE_BUFFERS_INCLUDED 1
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#define MOX_MOSS_INCLUDED 2
#include "../../include/moxSourceCluster/MOSS.hlsl"
#include "../../include/moxSourceCluster/IndirectPixels.hlsl"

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

// ALL THE PROBES THAT ARE HERE ARE NOT IN HASH GRID 

#define MOX_MOSS_MAX_AGE 500u

[shader("compute")]
[numthreads(128, 1 , 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if(id.x >= MOSS::generalBuffer[0].totalProbeCount) return;

    const MOSS::Probe probe = MOSS::probeBuffer[id.x];
    if(probe.valid == 0) return;                                   // already free

    const MOSS::Cascade cas = MOSS::cascadeBuffer[probe.cascadeIndex];
    if(inFrustum(probe.position , cas.cellSize))
    {
        uint32_t slot;
        InterlockedAdd(MOSS::generalBuffer[0].frustumCount , 1 , slot);
        MOSS::frustumBuffer[slot] = id.x;
        MOSS::probeBuffer[id.x].lastSeenFrame = int(generalBuffer.frameIndex);
        return;
    }

    const uint age = generalBuffer.frameIndex - uint(probe.lastSeenFrame);
    if(age < MOX_MOSS_MAX_AGE) return;                             // still alive

    MOSS::probeBuffer[id.x].valid = 0;                             // so it is not freed twice
    // the slot is cleared only if it still belongs to this probe
    MOSS::Probe old = probe;
    const int32_t hashSlot = MOSS::getHashIndex(probe.position , old.unpack(old.normal) , probe.cascadeIndex);
    int previous;
    InterlockedCompareExchange(MOSS::hashBuffer[hashSlot] , int(id.x) , -1 , previous);

    uint slot;
    InterlockedAdd(MOSS::generalBuffer[0].freeCount , 1u , slot);

    MOSS::freeBuffer[slot] = id.x;

    // now we clean the atlas
    const uint2 probeCoord = uint2(id.x % MOSS::generalBuffer[0].probePerRow , id.x / MOSS::generalBuffer[0].probePerRow);

    const uint2 atlasSize = uint2(MOSS::generalBuffer[0].width , MOSS::generalBuffer[0].height );

    [unroll]
    for(uint32_t y = 0 ; y < 8 ; y++)
    [unroll]
    for(uint32_t x = 0 ; x < 8 ; x++)
    {

        const uint2 texel = uint2(x , y);
        const uint2 atlasPixel = texel + probeCoord * MOX_MOSS_BASE_BUILD_SIZE;
        [branch] if(any(atlasSize <= atlasPixel)) continue;
        MOSS::TexelReservoir r = (MOSS::TexelReservoir)0;

        r.M = 0;
        r.normal = -1;
        r.valid = 0;

        MOSS::atlasBuffer[atlasPixel.y * MOSS::generalBuffer[0].width + atlasPixel.x] = r;
    }   
     
}
