#include "../../include/ShaderStructures/ShaderStructure.h"

#define MOX_SCENE_BUFFERS_INCLUDED 0
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#define MOX_SCENE_IMAGES_INCLUDED 1
#include "../../include/moxSourceCluster/SceneImages.hlsl"

uint32_t computeBit(const float3 radiance)
{
    const float lum = luminance(radiance);
    if(!(lum >= exp2(minLogRange))) return 0; 
    if(!isfinite(lum)) return 0;
    const float t = saturate((log2(lum) - minLogRange) / lumRange); 
    return min(uint(t * 254.0f + 1.0f), 255u);
}

groupshared uint localHist[256];

[shader("compute")]
[numthreads(8 , 8 ,1)]
void main(uint3 id : SV_DispatchThreadID , uint gi : SV_GroupIndex)
{
    [unroll]
    for(uint k = 0 ; k < 4 ; k++) localHist[gi * 4 + k] = 0;
    GroupMemoryBarrierWithGroupSync();

    uint32_t width , height;
    DLSSImage.GetDimensions(width , height);
    if(all(id.xy < uint2(width , height)))      // no early return : every thread has to reach the barriers
    {
        const uint32_t bit = computeBit(DLSSImage[id.xy].xyz);
        InterlockedAdd(localHist[bit] , 1);
    }
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for(uint b = 0 ; b < 4 ; b++)
    {
        const uint count = localHist[gi * 4 + b];
        if(count != 0) InterlockedAdd(histoGram[gi * 4 + b] , count);
    }
}
