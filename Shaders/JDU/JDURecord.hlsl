// the pass of the record of JDU : the colour of the result goes into the history of the colour ( the grid of JDU ) .
// one thread = one pixel of the GRID : the pixel of the full resolution that it was traced from ( gPixel ) gives the result .
// the training : the pool ( indirectImage is the full resolution there , it is the ground truth ) . the inference : indirectImage ( the grid of JDU ) , see writeResult of JDU.hlsl
// it must run AFTER JDUPass ( the net reads the raw signal of the neighbours , and the result REPLACES it ) and after the backstep ( it reads the raw signal too )
#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_BUFFERS_INCLUDED 0
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#define MOX_SCENE_IMAGES_INCLUDED 1
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#include "../../include/moxSourceCluster/IndirectPixels.hlsl"
#define MOX_JDU_INCLUDED 2
#include "../../include/AI/JDU/JDU.hlsl"

using namespace AI::JDU;

[shader("compute")]
[numthreads(8 , 8 , 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if(any(id.xy >= jduSize())) return;

    // the sky : JDUPass has written 0 there , the history is 0 too
    writeResult(id.xy , indirectFullImage[gPixel(id.xy)].xyz);
}
