#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SWAMP_INCLUDED 0
#include "../../include/AI/SWAMP/SWAMP.hlsl"

static const uint SWAMP_LOSS_WINDOW = 256u;   // the steps of Adam in one window of the loss

// one thread , once per frame BEFORE backstep : the step of Adam , the counter of the valid samples ( backstep fills it ) , the window of the loss
[shader("compute")]
[numthreads(8 , 8 , 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if(any(id.xy != uint2(0u , 0u))) return;

    AI::SWAMP::SWAMPGeneral[0].stepCount += 1;
    AI::SWAMP::SWAMPGeneral[0].validCount = 0;

    if((AI::SWAMP::SWAMPGeneral[0].stepCount % SWAMP_LOSS_WINDOW) == 0u && AI::SWAMP::SWAMPGeneral[0].lossCount > 0u)
    {
        AI::SWAMP::SWAMPGeneral[0].lossReport = AI::SWAMP::SWAMPGeneral[0].loss / float(AI::SWAMP::SWAMPGeneral[0].lossCount);
        AI::SWAMP::SWAMPGeneral[0].lossStep = AI::SWAMP::SWAMPGeneral[0].stepCount;
        AI::SWAMP::SWAMPGeneral[0].loss = 0.0f;
        AI::SWAMP::SWAMPGeneral[0].lossCount = 0u;
    }
}
