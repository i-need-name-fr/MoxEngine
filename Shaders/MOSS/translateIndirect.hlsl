#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_BUFFERS_INCLUDED 0
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#define MOX_MOSS_INCLUDED 1
#include "../../include/moxSourceCluster/MOSS.hlsl"

[shader("compute")]
[numthreads(1 , 1 , 1)]
void main()
{
    MOSS::indirectBuffer[0] = 1;
    MOSS::indirectBuffer[1] = MOSS::generalBuffer[0].frustumCount;
    MOSS::indirectBuffer[2] = 1;
    MOSS::generalBuffer[0].frustumCount = 0;   // for the next frame
}