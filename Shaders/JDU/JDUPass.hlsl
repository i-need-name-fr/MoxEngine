#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_BUFFERS_INCLUDED 0
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#define MOX_SCENE_IMAGES_INCLUDED 1
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#include "../../include/moxSourceCluster/IndirectPixels.hlsl"
#include "../../include/AI/CoopVec.hlsl"
// the functions and the constants of NKPD are used by JDU ( JDU.hlsl asks for it ) , its resources are NOT read here : the set only has to be declared
#define MOX_NKPD_INCLUDED 3
#include "../../include/AI/NKPD/NKPD.hlsl"
#define MOX_JDU_INCLUDED 2
#include "../../include/AI/JDU/JDU.hlsl"

using namespace AI::JDU;

[shader("compute")]
[numthreads(8 , 8 , 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if(any(id.xy >= directSize())) return;

    const uint2 pixel = directToJduPixel(id.xy);
    const bool owner = all(gPixel(pixel) == id.xy);

    if(pixelCheck[id.xy] != COLOR_PIXEL)
    {
        indirectFullImage[id.xy] = float4(0.0f , 0.0f , 0.0f , 1.0f);
        if(owner) writeHistoryCount(pixel , 0.0f);
        return;
    }

    const JDUOptimal info = buildJDUInfo(id.xy);
    float history;
    const float3 result = askJDU(info , history , 1.0f);
    indirectFullImage[id.xy] = float4(result , 1.0f);

    if(owner) writeHistory(info);
}