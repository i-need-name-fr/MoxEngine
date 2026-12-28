#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_MOSS_INCLUDED 0
#include "../../include/moxSourceCluster/MOSS.hlsl"

// before requestPositions : one thread , so nothing races with the atomics of the next passes
[shader("compute")]
[numthreads(1 , 1 , 1)]
void main()
{
    MOSS::generalBuffer[0].requestedCount = 0;
    MOSS::generalBuffer[0].frustumCount = 0;     // allocation fills the list again
    MOSS::generalBuffer[0].tempRequestedCount = 0;
    MOSS::indirectBuffer[0] = 0;
    MOSS::indirectBuffer[1] = 1;
    MOSS::indirectBuffer[2] = 1;
}
