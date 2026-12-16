// the net has made the clean diffuse ( diffuseResult ) : it goes to diffuseImage , the image that PostProcess reads
#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_IMAGES_INCLUDED 0
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#ifndef MOX_MUD_DEBUG_HISTORY
#define MOX_MUD_DEBUG_HISTORY 0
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

    // the sky is not in the net : diffuseResult is empty there , the sky stays as it is in diffuseImage
    if(pixelCheck[id.xy] != COLOR_PIXEL) return;

    const float4 old = diffuseImage[id.xy];
#if MOX_MUD_DEBUG_HISTORY
    // 1 : the age of the history ( red = none / just reset , green = 64 frames ) . look at it while moving : where it is red the history was rejected
    const float age = saturate(AI::MUD::diffuseResult[id.xy].a / 64.0f);
    diffuseImage[id.xy] = float4(1.0f - age , age , 0.0f , old.w);
#else
    diffuseImage[id.xy] = float4(AI::MUD::diffuseResult[id.xy].xyz , old.w);
#endif
}
