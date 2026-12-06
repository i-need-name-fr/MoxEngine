#include "../../include/ShaderStructures/ShaderStructure.h"

#define MOX_SCENE_BUFFERS_INCLUDED 0
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#define MOX_CASCADE_SHADOW_INCLUDED 1
#include "../../include/moxSourceCluster/CascadeShadow.hlsl"



[shader("compute")]
[numthreads(1 , 1 , 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    CSM::CascadeInfo info = cascadeInfos[id.x];
    float3 pos;
    float4x4 view;

    if(info.index == MOX_CSM_SKY_CASCADE)
    {
        // the sky cascade : from above the player straight down . the up vector is horizontal ( the direction is parallel to Y )
        pos = generalBuffer.playerPosition + float3(0.0f , info.height , 0.0f);
        view = lookAt(pos , pos + float3(0.0f , -1.0f , 0.0f) , float3(0.0f , 0.0f , -1.0f));
    }
    else
    {
        pos = generalBuffer.playerPosition - info.height * sunBuffer.direction;
        view = lookAt(pos , pos + sunBuffer.direction , (abs(sunBuffer.direction.y) < 0.9999f) ? float3(0.0f , 1.0f , 0.0f) : float3(1.0f , 0.0f , 0.0f));
    }

    const float4x4 proj = ortho(-info.distance , info.distance , -info.distance , info.distance , 0.1f , info.height + info.distance);   // the box of the cascade is the sphere of the radius distance around the player , the camera is height away from it
    info.model = mul(proj , view);
    cascadeInfos[id.x] = info;
}