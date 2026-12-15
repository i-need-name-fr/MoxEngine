#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_LICHEN_INCLUDED 0
#include "../../include/moxSourceCluster/Lichen.hlsl"
#define MOX_SCENE_BUFFERS_INCLUDED 1
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"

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

    Lichen::probeBuffer[id.x].flag = MOX_LICHEN_PROBE_DEAD_FLAG;

    int previous;
    InterlockedCompareExchange(Lichen::hashBuffer[Lichen::getHashIndex(probe.position)] , int(id.x) , -1 , previous);

    uint slot;
    InterlockedAdd(Lichen::generalBuffer[0].freeCount , 1 , slot);
    Lichen::freeBuffer[slot] = id.x;
}