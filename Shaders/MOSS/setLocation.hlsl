#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_IMAGES_INCLUDED 0
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#define MOX_SCENE_BUFFERS_INCLUDED 1
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#define MOX_MOSS_INCLUDED 2
#include "../../include/moxSourceCluster/MOSS.hlsl"
#include "../../include/moxSourceCluster/IndirectPixels.hlsl"

groupshared MOSS::TexelReservoir sharedTexels[64];

[shader("compute")]
[numthreads( 64 , 1 , 1)] // is from frustum buffer 
void main(uint3 id : SV_DispatchThreadID , uint3 DTid : SV_GroupThreadID)
{
    const bool outOfRange = MOSS::generalBuffer[0].frustumCount <= id.y;

    
}
