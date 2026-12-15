#include "../../include/ShaderStructures/ShaderStructure.h"
#include "../../include/AI/CoopVec.hlsl"
#define MOX_SCENE_IMAGES_INCLUDED 0
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#define MOX_SCENE_BUFFERS_INCLUDED 1
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#include "../../include/moxSourceCluster/IndirectPixels.hlsl"
#if MOX_MUD_TRAINING_REQUIRED
    #define MOX_NKPD_INCLUDED 4
#else
    #define MOX_NKPD_INCLUDED 3
#endif
#include "../../include/AI/NKPD/NKPD.hlsl"
#if MOX_MUD_TRAINING_REQUIRED
    // the raw indirect is in the pool of JDU ( MUD.hlsl reads it )
    #define MOX_JDU_INCLUDED 3
    #include "../../include/AI/JDU/JDU.hlsl"
#endif
#define MOX_MUD_INCLUDED 2
#include "../../include/AI/MUD/MUD.hlsl"


static const uint MUD_LOSS_WINDOW = 256u;   // the steps of Adam in one window of the loss

// one thread , once per frame BEFORE backstep : the step of Adam , the counter of the valid samples ( backstep fills it ) , the window of the loss
[shader("compute")]
[numthreads(8 , 8 , 1)]
void main(uint3 id :SV_DispatchThreadID)
{
    if(any(id.xy != uint2(0u , 0u))) return;

    AI::MUD::MUDGeneral[0].stepCount += 1;
    AI::MUD::MUDGeneral[0].validCount = 0;

    if((AI::MUD::MUDGeneral[0].stepCount % MUD_LOSS_WINDOW) == 0u && AI::MUD::MUDGeneral[0].lossCount > 0u)
    {
        AI::MUD::MUDGeneral[0].lossReport = AI::MUD::MUDGeneral[0].loss / float(AI::MUD::MUDGeneral[0].lossCount);
        AI::MUD::MUDGeneral[0].lossStep = AI::MUD::MUDGeneral[0].stepCount;
        AI::MUD::MUDGeneral[0].loss = 0.0f;
        AI::MUD::MUDGeneral[0].lossCount = 0u;
    }
}
