#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_JDU_INCLUDED 0
#include "../../include/AI/JDU/JDU.hlsl"
using namespace AI::JDU;

[shader("compute")]
[numthreads(1 , 1 , 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    JDUGeneral[0].stepCount += 1;
    JDUGeneral[0].validCount = 0;
}
