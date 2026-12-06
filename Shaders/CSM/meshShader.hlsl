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

struct VsOutput
{
    float4 clipPos : SV_Position;
    [[vk::location(0)]] float2 uv                     : TEXCOORD0;
    [[vk::location(1)]] nointerpolation uint LUTindex : TEXCOORD1;
};

struct Payload
{
    uint layoutIndex[TASK_GROUP_SIZE];
    uint meshletID[TASK_GROUP_SIZE];
};

[shader("mesh")]
[numthreads(128 , 1 , 1)]
[outputtopology("triangle")]
void main(uint gtid : SV_GroupThreadID , uint gid : SV_GroupID , in payload Payload load , out vertices VsOutput output[ms::MAX_BOUND_VERTEX_COUNT] , out indices uint3 ind[ms::MAX_BOUND_TRIANGLE_COUNT])
{
    const uint layoutIndex = load.layoutIndex[gid];
    const ms::Meshlet m = meshlets[load.meshletID[gid]];

    SetMeshOutputCounts(m.vertexCount , m.indexCount);

    const InstanceData layout = instanceLayoutBuffer[layoutIndex];
    const MeshData mesh = meshBuffer[layout.meshDataIndex];

    if(gtid < m.vertexCount)
    {
        const Vertex v = vertices[mVertices[m.firstVertex + gtid] + mesh.firstVertex];
        const float4x4 model = instanceBuffer[mesh.instanceIndex];
        const float3 world = mul(model , float4(v.position , 1.0f)).xyz;

        output[gtid].clipPos = mul(cascadeInfos[push.cascade].model , float4(world , 1.0f));
        output[gtid].uv = v.UV;
        output[gtid].LUTindex = layout.LUT_index;
    }

    if(gtid < m.indexCount)
    {
        ind[gtid] = uint3(mIndices[m.firstIndex + gtid * 3] , mIndices[m.firstIndex + gtid * 3 + 1] , mIndices[m.firstIndex + gtid * 3 + 2]);
    }
}
