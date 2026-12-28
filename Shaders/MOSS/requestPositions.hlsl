#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_IMAGES_INCLUDED 0
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#define MOX_SCENE_BUFFERS_INCLUDED 1
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#define MOX_MOSS_INCLUDED 2
#include "../../include/moxSourceCluster/MOSS.hlsl"
#include "../../include/moxSourceCluster/IndirectPixels.hlsl"

[shader("compute")]
[numthreads( 8, 8 , 1)] // dispatch is made within direct size
void main(uint3 id : SV_DispatchThreadID , uint3 DTid : SV_GroupThreadID)
{
    // we are going to be using only 1 in 4x4 pixel per probe , or 8x8
    if(any(id.xy >= directSize())) return;

    const uint2 divisor = uint2(MOX_MOSS_PROBE_DIVISOR , MOX_MOSS_PROBE_DIVISOR);
    if(any(DTid.xy % divisor != 0u)) return;

    uint32_t seed = initSeed(id.xy , generalBuffer.frameIndex);
    const int2 offset = int2(int32_t(rand(seed) * float(MOX_MOSS_PROBE_DIVISOR)) ,int32_t(rand(seed) * float(MOX_MOSS_PROBE_DIVISOR)));

    const int2 pixel = offset + id.xy;
    if(any(uint2(pixel) >= directSize())) return;       // the jitter can step over the edge
    if(pixelCheck[pixel] != COLOR_PIXEL) return;        // the sky asks for nothing

    const float3 normal = normalImage[pixel].xyz;
    const float3 position = positionImage[pixel].xyz;

    const bool undefinedSlot = MOSS::getProbeIndex(position , normal) == NON_VALID_SLOT ;
    [branch] if(!undefinedSlot)
    {

        MOSS::writeGeometry(position , normal); // if the slot is already valid , it wont be doing anything , so no if else tbh
        return;
    }

    // we are asking a specific shape for a probe to be provided with
    MOSS::RequestedShape shape = (MOSS::RequestedShape)0;


    shape.normal = shape.pack(normal);
    shape.position = position;

    uint32_t slot;

    InterlockedAdd(MOSS::generalBuffer[0].requestedCount , 1, slot);
    InterlockedAdd(MOSS::generalBuffer[0].tempRequestedCount , 1);

    uint32_t capacity , stride;
    MOSS::requestBuffer.GetDimensions(capacity , stride);
    if(slot >= capacity) return;
    InterlockedMax(MOSS::indirectBuffer[0] , slot / 64u + 1u);

    MOSS::requestBuffer[slot] = shape;
}
