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

struct VsOutput
{
    float4 clipPos : SV_Position;
    [[vk::location(0)]] float2 uv                     : TEXCOORD0;
    [[vk::location(1)]] nointerpolation uint LUTindex : TEXCOORD1;
};

[shader("pixel")]
void main(VsOutput input)
{
    const LUT lut = LUT_Buffer[input.LUTindex];
    if(lut.alphaMode != 0 && lut.diffuseID != NON_VALID_SLOT)
    {
        const uint id = txVirtualBuffer[lut.diffuseID];
        if(textureHub[id].Sample(txSampler , input.uv).a < lut.alphaCutoff) discard;
    }
}
