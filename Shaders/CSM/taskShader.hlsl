#include "../../include/ShaderStructures/ShaderStructure.h"

#define MOX_TEXTURE_HUB_INCLUDED 0
#include "../../include/moxSourceCluster/TextureHub.hlsl"
#define MOX_VERTEX_HEAP_INCLUDED 1
#include "../../include/moxObject/VertexHeap.hlsl"
#define MOX_CASCADE_SHADOW_INCLUDED 2
#include "../../include/moxSourceCluster/CascadeShadow.hlsl"

// the same push constant for the culling and the mesh shader ( mCSMPass.hpp )
[[vk::push_constant]] struct
{
    uint32_t cascade;    // the cascade of this draw
    uint32_t max;        // the instances of the layout ( the culling : one group = one instance )
    uint32_t capacity;   // the slots of slotsBuffer
    uint32_t groups;     // the groups of the culling : the LAST one to finish makes the draw command
} push;

static const uint TASK_GROUP_SIZE = 32;

struct Payload
{
    uint layoutIndex[TASK_GROUP_SIZE];
    uint meshletID[TASK_GROUP_SIZE];
};

groupshared Payload sPayload;
groupshared uint totalCount;

[shader("amplification")]
[numthreads(TASK_GROUP_SIZE , 1 , 1)]
void main(uint3 groupID : SV_GroupID , uint threadIndex : SV_GroupIndex)
{
    if(threadIndex == 0) totalCount = 0;
    GroupMemoryBarrierWithGroupSync();

    const uint visibleCount = indirectBuffer[1].groupCountX;
    const uint slotIndex = groupID.x * TASK_GROUP_SIZE + threadIndex;

    if(slotIndex < visibleCount)
    {
        const VisibleMeshlet entry = slotsBuffer[slotIndex];
        uint slot;
        InterlockedAdd(totalCount , 1 , slot);
        sPayload.layoutIndex[slot] = entry.instanceLayoutIndex;
        sPayload.meshletID[slot] = entry.meshletID;
    }

    GroupMemoryBarrierWithGroupSync();

    DispatchMesh(totalCount , 1 , 1 , sPayload);
}
