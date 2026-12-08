// the descriptor sets ( the same in task , mesh and fragment )
#include "../../include/ShaderStructures/ShaderStructure.h"

#define MOX_TEXTURE_HUB_INCLUDED 0
#include "../../include/moxSourceCluster/TextureHub.hlsl"
#define MOX_SCENE_BUFFERS_INCLUDED 1
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#define MOX_SCENE_IMAGES_INCLUDED 2
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#define MOX_VERTEX_HEAP_INCLUDED 3
#include "../../include/moxObject/VertexHeap.hlsl"

static const uint TASK_GROUP_SIZE = 32;

// the payload of the group : the data of EVERY meshlet of the group ( the meshlets of one group are not of one instance any more : the list of the culling is mixed )
struct Payload
{
    uint layoutIndex[TASK_GROUP_SIZE];
    uint32_t LOD[TASK_GROUP_SIZE];
    uint meshletID[TASK_GROUP_SIZE];
};

static const float distances[4] = {100.0f * 100.0f , 50.0f * 50.0f , 20.0f * 20.0f , 5.0f * 5.0f};
uint32_t getLOD(const float3 P)
{

    const float3 dist = generalBuffer.playerPosition - P;
    const float distSq = dot(dist , dist);

    [unroll]
    for(int32_t i = 3 ; i >= 0 ; i--)
    {
        if(distSq <= distances[i]) return i + 1;
    }

    return 1;
}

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

    bool visible = false;
    uint layoutIndex = 0;
    uint meshletID = 0;
    uint32_t LOD = 1;

    if(slotIndex < visibleCount)
    {
        const VisibleMeshlet entry = slotsBuffer[slotIndex];
        layoutIndex = entry.instanceLayoutIndex;
        meshletID = entry.meshletID;
        visible = true;

#if MOX_TESSELLATION_REQUIRED
        [branch] if(features.Tesselation)
        {
            const InstanceData layout = instanceLayoutBuffer[layoutIndex];
            const MeshData mesh = meshBuffer[layout.meshDataIndex];
            const float4x4 model = instanceBuffer[mesh.instanceIndex];
            const ms::MeshletBound bound = boundBuffer[meshletID];
            LOD = getLOD(mul(model , float4(bound.sphere.xyz , 1.0f)).xyz);
        }
#endif
    }

    if(visible)
    {
        uint slot;
        InterlockedAdd(totalCount , 1 , slot);
        sPayload.layoutIndex[slot] = layoutIndex;
        sPayload.meshletID[slot] = meshletID;
        sPayload.LOD[slot] = LOD;   // 1 without the tessellation ( MOX_TESSELLATION_REQUIRED )
    }

    GroupMemoryBarrierWithGroupSync();

    DispatchMesh(totalCount , 1 , 1 , sPayload);
}
