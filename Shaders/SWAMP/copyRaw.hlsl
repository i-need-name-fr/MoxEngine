// TRAINING only : the raw diffuse and indirect are saved before ReBLUR ( the teacher ) cleans diffuseImage and indirectImage in place .
// backstep.hlsl reads it from prevAccumDiffuse and prevAccumIndirect : nobody reads them after the forward ( the history is diffuseResult , indirectResult )
#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_IMAGES_INCLUDED 0
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#define MOX_SCENE_BUFFERS_INCLUDED 1
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#include "../../include/moxSourceCluster/IndirectPixels.hlsl"
#define MOX_SWAMP_INCLUDED 2
#include "../../include/AI/SWAMP/SWAMP.hlsl"

[shader("compute")]
[numthreads(8 , 8 , 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if(any(id.xy >= directSize())) return;

    AI::SWAMP::prevAccumDiffuse[id.xy] = float4(diffuseImage[id.xy].xyz , 0.0f);
    if(all(id.xy < indirectSize())) AI::SWAMP::prevAccumIndirect[id.xy] = float4(indirectImage[id.xy].xyz , 0.0f);
}
