// TRAINING only : the raw diffuse is copied before NKPD ( the teacher ) makes diffuseImage clean . MUD reads the raw signal from diffuseResult
#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_IMAGES_INCLUDED 0
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#define MOX_SCENE_BUFFERS_INCLUDED 2
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#include "../../include/moxSourceCluster/IndirectPixels.hlsl"
#if MOX_MUD_TRAINING_REQUIRED
    #define MOX_NKPD_INCLUDED 4
#else
    #define MOX_NKPD_INCLUDED 3
#endif
#include "../../include/AI/NKPD/NKPD.hlsl"
#if MOX_MUD_TRAINING_REQUIRED
    #define MOX_JDU_INCLUDED 3
    #include "../../include/AI/JDU/JDU.hlsl"
#endif
#define MOX_MUD_INCLUDED 1
#include "../../include/AI/MUD/MUD.hlsl"

[shader("compute")]
[numthreads(8 , 8 , 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint width , height;
    diffuseImage.GetDimensions(width , height);
    if(any(id.xy >= uint2(width , height))) return;

    // the alpha of diffuseResult is the count of the history in the inference , in the training the count is the one of NKPD : 0 here
    AI::MUD::diffuseResult[id.xy] = float4(diffuseImage[id.xy].xyz , 0.0f);
}
