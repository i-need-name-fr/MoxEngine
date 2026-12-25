#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_IMAGES_INCLUDED 0
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#define MOX_SCENE_BUFFERS_INCLUDED 1
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#define MOX_MOSS_INCLUDED 2
#include "../../include/moxSourceCluster/MOSS.hlsl"
#include "../../include/moxSourceCluster/IndirectPixels.hlsl"
#define MOX_ATMO_SCAT_INCLUDED 3
#include "../../include/moxSourceCluster/AtmoScat.hlsl"
#define MOX_VERTEX_HEAP_INCLUDED 4
#include "../../include/moxObject/VertexHeap.hlsl"
#define MOX_TEXTURE_HUB_INCLUDED 5
#include "../../include/moxSourceCluster/TextureHub.hlsl"
#define MOX_LIGHT_HUB_INCLUDED 6
#include "../../include/moxSourceCluster/LightHub.hlsl"
#define MOX_RESTIR_INCLUDED 7
#include "../../include/moxSourceCluster/SceneResTIR.hlsl"
#define MOX_NRC_INCLUDED 8
#include "../../include/AI/CoopVec.hlsl"
#include "../../include/AI/NRC/NRC.hlsl"

groupshared MOSS::TexelReservoir sharedTexels[64]; // will be used for spatial accumulation


[shader("compute")]
[numthreads( 64 , 1 , 1)] // is from frustum buffer 
void main(uint3 id : SV_DispatchThreadID , uint3 DTid : SV_GroupThreadID)
{
    const bool requiredStop = MOSS::generalBuffer[0].frustumCount <= id.y;

    
}
