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
    const uint2 size = directSize();
    const uint2 tiles = (size + MOX_NKPD_RESOLUTION_DIVISOR - 1u) / MOX_NKPD_RESOLUTION_DIVISOR;
    const bool insideTile = all(id.xy < tiles);

    uint seed = initSeed(id.xy , generalBuffer.frameIndex);
    const uint2 offset = uint2(AI::NKPD::randomNumberIn(seed , MOX_NKPD_RESOLUTION_DIVISOR) , AI::NKPD::randomNumberIn(seed , MOX_NKPD_RESOLUTION_DIVISOR));
    const uint2 pixel = min(id.xy * MOX_NKPD_RESOLUTION_DIVISOR + offset , size - 1u);

    // the sky has no ground truth
    const bool valid = insideTile && (pixelCheck[pixel] == COLOR_PIXEL);

    const JDUOptimal info = buildJDUInfo(pixel);
    const float3 ideal = readIdeal(pixel);

    // Adam divides the gradient by the count of the valid samples . the threads outside of the tiles still go through the function ( the cooperative vector works with the whole wave ) , their gradient is 0
    if(valid)
    {
        InterlockedAdd(JDUGeneral[0].validCount , 1);
    }

    float3 result;
    processBackStep(getJDUBuffers() , ideal , info , valid , result);
}
