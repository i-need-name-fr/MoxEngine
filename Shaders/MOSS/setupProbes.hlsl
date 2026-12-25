#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_BUFFERS_INCLUDED 0
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#define MOX_MOSS_INCLUDED 1
#include "../../include/moxSourceCluster/MOSS.hlsl"
#include "../../include/moxSourceCluster/IndirectPixels.hlsl"

[shader("compute")]
[numthreads(64 , 1 , 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    const uint id = tid.x;

    uint capacity , stride;
    MOSS::requestBuffer.GetDimensions(capacity , stride);
    if(id >= min(MOSS::generalBuffer[0].requestedCount , capacity)) return;

    MOSS::RequestedShape shape = MOSS::requestBuffer[id];
    const float3 N = shape.unpack(shape.normal);
    const int32_t cascade = MOSS::getCascadeIndex(shape.position);
    const int32_t hashIndex = MOSS::getHashIndex(shape.position , N , cascade);

    int previous;
    InterlockedCompareExchange(MOSS::hashBuffer[hashIndex] , NON_VALID_SLOT , -2 , previous);
    if(previous != NON_VALID_SLOT) return;

    uint count;
    InterlockedAdd(MOSS::generalBuffer[0].freeCount , -1 , count);    // -1
    if(count == 0u || count > MOSS::generalBuffer[0].totalProbeCount)          // пусто
    {
        InterlockedAdd(MOSS::generalBuffer[0].freeCount , 1u);
        MOSS::hashBuffer[hashIndex] = -1;
        return;
    }
    const uint freeSlot = MOSS::freeBuffer[count - 1u];

    MOSS::Probe probe = (MOSS::Probe)0;
    probe.position = shape.position;
    probe.normal = shape.normal;
    probe.cascadeIndex = cascade;
    probe.valid = 1;
    probe.lastSeenFrame = generalBuffer.frameIndex;

    MOSS::probeBuffer[freeSlot] = probe;
    MOSS::hashBuffer[hashIndex] = int(freeSlot);
}