#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_JDU_INCLUDED 0
#include "../../include/AI/JDU/JDU.hlsl"
using namespace AI::JDU;

static const uint JDU_LOSS_WINDOW = 256u;   // the steps of Adam in one window of the loss ( ~10 seconds )

[shader("compute")]
[numthreads(1 , 1 , 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    JDUGeneral[0].stepCount += 1;
    JDUGeneral[0].validCount = 0;

    if((JDUGeneral[0].stepCount % JDU_LOSS_WINDOW) == 0u && JDUGeneral[0].lossCount > 0u)
    {
        const float count = float(JDUGeneral[0].lossCount);
        JDUGeneral[0].lossReport = JDUGeneral[0].loss / count;
        JDUGeneral[0].baseReport = JDUGeneral[0].baseSum / count;
        JDUGeneral[0].lumReport = JDUGeneral[0].lumSum / count;
        JDUGeneral[0].lossStep = JDUGeneral[0].stepCount;

        [unroll]
        for(uint group = 0 ; group < 4 ; group++)
        {
            const float groupCount = float(max(JDUGeneral[0].catCount[group] , 1u));
            JDUGeneral[0].catLossReport[group] = JDUGeneral[0].catLoss[group] / groupCount;
            JDUGeneral[0].catBaseReport[group] = JDUGeneral[0].catBase[group] / groupCount;
            JDUGeneral[0].catCountReport[group] = JDUGeneral[0].catCount[group];
            JDUGeneral[0].catLoss[group] = 0.0f;
            JDUGeneral[0].catBase[group] = 0.0f;
            JDUGeneral[0].catCount[group] = 0u;
        }

        JDUGeneral[0].loss = 0.0f;
        JDUGeneral[0].baseSum = 0.0f;
        JDUGeneral[0].lumSum = 0.0f;
        JDUGeneral[0].lossCount = 0u;
    }
}
