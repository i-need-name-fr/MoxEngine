// the net has made the clean diffuse ( diffuseResult ) : it goes to diffuseImage , the image that PostProcess reads
#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_IMAGES_INCLUDED 0
#include "../../include/moxSourceCluster/SceneImages.hlsl"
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
    diffuseImage[id.xy] = float4(AI::MUD::diffuseResult[id.xy].xyz , old.w);
}
