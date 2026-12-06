#include "../../include/ShaderStructures/ShaderStructure.h"

#define MOX_TEXTURE_HUB_INCLUDED 0
#include "../../include/moxSourceCluster/TextureHub.hlsl"
#define MOX_VERTEX_HEAP_INCLUDED 1
#include "../../include/moxObject/VertexHeap.hlsl"
#define MOX_CASCADE_SHADOW_INCLUDED 2
#include "../../include/moxSourceCluster/CascadeShadow.hlsl"

[[vk::push_constant]] struct
{
    uint32_t cascade;    // the cascade of this draw
    uint32_t max;        // the instances of the layout ( the culling : one group = one instance )
    uint32_t capacity;   // the slots of slotsBuffer
    uint32_t groups;     // the groups of the culling : the LAST one to finish makes the draw command
} push;

static const uint TASK_GROUP_SIZE = 32;

bool inCascade(const float4x4 m , const float3 P , const float r)
{
    const float4 c = mul(m , float4(P , 1.0f));
    const float rx = r * length(m[0].xyz);
    const float ry = r * length(m[1].xyz);
    const float rz = r * length(m[2].xyz);
    return abs(c.x) <= 1.0f + rx && abs(c.y) <= 1.0f + ry && c.z >= -rz && c.z <= 1.0f + rz;
}

[shader("compute")]
[numthreads(TASK_GROUP_SIZE , 1 , 1)]
void main(uint3 groupID : SV_GroupID , uint threadIndex : SV_GroupIndex)
{
    const float4x4 cascadeMatrix = cascadeInfos[push.cascade].model;
    const uint instanceLayoutIndex = groupID.x;

    bool objectVisible = false;
    MeshData data = (MeshData)0;
    ms::GeometryData geom = (ms::GeometryData)0;
    float4x4 model = (float4x4)0;

    if(instanceLayoutIndex < push.max)
    {
        const InstanceData layout = instanceLayoutBuffer[instanceLayoutIndex];
        if(layout.needsToBeDraw)
        {
            data = meshBuffer[layout.meshDataIndex];
            geom = geometryBuffer[data.geometryIndex];
            model = instanceBuffer[data.instanceIndex];
            objectVisible = inCascade(cascadeMatrix , data.boxCenter , data.boxRadius);
        }
    }

    if(objectVisible)
    {
        for(uint i = threadIndex ; i < geom.meshletCount ; i += TASK_GROUP_SIZE)
        {
            const uint32_t meshletID = geom.meshletOffset + i;
            const ms::MeshletBound bound = boundBuffer[meshletID];

            const float3 center = mul(model , float4(bound.sphere.xyz , 1.0f)).xyz;
            const float scaleX = length(float3(model[0][0] , model[1][0] , model[2][0]));
            const float scaleY = length(float3(model[0][1] , model[1][1] , model[2][1]));
            const float scaleZ = length(float3(model[0][2] , model[1][2] , model[2][2]));
            const float radius = bound.sphere.w * max(scaleX , max(scaleY , scaleZ));

            if(inCascade(cascadeMatrix , center , radius))
            {
                uint slot;
                InterlockedAdd(indirectBuffer[1].groupCountX , 1 , slot);
                if(slot < push.capacity)
                {
                    VisibleMeshlet visible;
                    visible.instanceLayoutIndex = instanceLayoutIndex;
                    visible.meshletID = meshletID;
                    slotsBuffer[slot] = visible;
                }
            }
        }
    }

    DeviceMemoryBarrier();
    GroupMemoryBarrierWithGroupSync();

    if(threadIndex == 0)
    {
        uint finished;
        InterlockedAdd(indirectBuffer[1].groupCountY , 1 , finished);
        if(finished + 1 == push.groups)
        {
            uint count;
            InterlockedAdd(indirectBuffer[1].groupCountX , 0 , count);
            count = min(count , push.capacity);

            indirectBuffer[1].groupCountX = count;                    // the task shader reads it
            indirectBuffer[0].groupCountX = (count + TASK_GROUP_SIZE - 1) / TASK_GROUP_SIZE;
        }
    }
}
