#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_LICHEN_INCLUDED 0
#include "../../include/moxSourceCluster/Lichen.hlsl"
#define MOX_SCENE_BUFFERS_INCLUDED 1
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"


[shader("compute")]
[numthreads(64 , 1 ,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const uint capacity = Lichen::generalBuffer[0].probeCount * Lichen::generalBuffer[0].probeCount;
    if(id.x >= min(Lichen::generalBuffer[0].requestedCount , capacity)) return;

    Lichen::Shape shape = Lichen::requestBuffer[id.x];

    const int hashSlot = Lichen::getHashIndex(shape.position);
    int previous;
    InterlockedCompareExchange(Lichen::hashBuffer[hashSlot] , -1 , -2 , previous);
    if(previous != -1) return;

    uint prev;
    InterlockedAdd(Lichen::generalBuffer[0].freeCount , -1 , prev);
    if(int(prev) <= 0)
    {
        InterlockedAdd(Lichen::generalBuffer[0].freeCount , 1);   // пул пуст
        Lichen::hashBuffer[hashSlot] = -1;
        return;
    }
    const uint slot = Lichen::freeBuffer[prev - 1];

    const uint perRow = Lichen::generalBuffer[0].probeCount;
    const int  build  = int(Lichen::generalBuffer[0].buildSize);
    const int2 tile   = int2(slot % perRow , slot / perRow) * build;

    [loop] for(int y = 0 ; y < build ; y++)
    [loop] for(int x = 0 ; x < build ; x++)
        Lichen::atlasImage[tile + int2(x , y)] = 0.0f;

    Lichen::Probe probe = Lichen::probeBuffer[slot];
    probe.position = shape.position;
    probe.normal = shape.getDirection();
    probe.radius = 1.0f;
    probe.flag = MOX_LICHEN_PROBE_ALIVE_FLAG;
    Lichen::probeBuffer[slot] = probe;

    Lichen::hashBuffer[hashSlot] = int(slot); // new probe
}