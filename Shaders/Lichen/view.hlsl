#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_BUFFERS_INCLUDED 0
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#define MOX_SCENE_IMAGES_INCLUDED 1
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#define MOX_LICHEN_INCLUDED 2
#include "../../include/moxSourceCluster/Lichen.hlsl"

// every probe has its own color , a white dot : the position of the probe , dark red : the cell has no probe

[shader("compute")]
[numthreads(8 , 8 , 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint width , height;
    HDRImage.GetDimensions(width , height);
    if(any(id.xy >= uint2(width , height))) return;
    if(pixelCheck[id.xy] != COLOR_PIXEL) return;

    const float3 P = positionImage[id.xy].xyz;
    if(!Lichen::reachable(P , generalBuffer.playerPosition)) return;

    const int probeID = Lichen::hashBuffer[Lichen::getHashIndex(P)];
    if(probeID < 0)
    {
        HDRImage[id.xy] = float4(0.15f , 0.0f , 0.0f , 1.0f);
        return;
    }

    float3 color = frac(float3(0.1031f , 0.1137f , 0.0973f) * float(probeID + 1)) * 0.6f + 0.1f;
    if(length(Lichen::probeBuffer[probeID].position - P) < 0.08f) color = 1.0f;

    HDRImage[id.xy] = float4(color , 1.0f);
}
