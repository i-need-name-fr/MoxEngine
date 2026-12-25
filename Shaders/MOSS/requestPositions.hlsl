#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_IMAGES_INCLUDED 0
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#define MOX_SCENE_BUFFERS_INCLUDED 1
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#define MOX_MOSS_INCLUDED 2
#include "../../include/moxSourceCluster/MOSS.hlsl"
#include "../../include/moxSourceCluster/IndirectPixels.hlsl"

#define MOX_MOSS_PROBE_DIVISOR 4u

[shader("compute")]
[numthreads( 8, 8 , 1)] // dispatch is made within direct size
void main(uint3 id : SV_DispatchThreadID , uint3 DTid : SV_GroupThreadID)
{
    // we are going to be using only 1 in 4x4 pixel per probe , or 8x8
    if(any(id.xy >= directSize())) return;

    const uint2 divisor = uint2(MOX_MOSS_PROBE_DIVISOR , MOX_MOSS_PROBE_DIVISOR);
    if(any(DTid.xy % divisor != 0u)) return;
    const bool undefinedSlot = true; // will be here , MOSSValidAt(P , generalBuffer.playerPosition)
    [branch] if(!undefinedSlot) return;

    // we are asking a specific shape for a probe to be provided with
    MOSS::RequestedShape shape = (MOSS::RequestedShape)0;
    const float3 normal = normalImage[id.xy].xyz;
    const float3 position = positionImage[id.xy].xyz;

    shape.normal = shape.pack(normal);
    shape.position = position;

    uint32_t slot;

    InterlockedAdd(MOSS::generalBuffer[0].requestedCount , 1, slot);
    InterlockedMax(MOSS::indirectBuffer[0] , slot / 64u + 1u);

    MOSS::requestBuffer[slot] = shape;

    
}
