#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_BUFFERS_INCLUDED 0
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#include "../../include/AI/CoopVec.hlsl"
#define MOX_NRC_INCLUDED 1
#include "../../include/AI/NRC/NRC.hlsl"
#define MOX_SCENE_IMAGES_INCLUDED 2
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#define MOX_RSP_INCLUDED 3
#include "../../include/moxSourceCluster/RSP.hlsl"
using namespace AI::NRC;

#define MOX_NRC_RSP_DIRECTIONS 4   // the label is the average of so many directions ( only reads of a buffer )

bool askLabel(const float3 P , const float3 N , inout uint seed , out float3 label)
{
    float3 tangent , bitangent;
    buildONB(N , tangent , bitangent);

    label = 0.0f;
    uint count = 0u;
    [unroll] for(uint i = 0 ; i < MOX_NRC_RSP_DIRECTIONS ; i++)
    {
        const float r = rand(seed);
        const float phi = 2.0f * PI * rand(seed);
        const float3 L = normalize(sqrt(r) * cos(phi) * tangent + sqrt(r) * sin(phi) * bitangent + sqrt(1.0f - r) * N);

        float distance;
        const float3 radiance = RSP::askPrevRSP(L , P , N , distance);
        if(distance <= 0.0f || any(!isfinite(radiance))) continue;   // distance 0 : nothing was found , it is not a black light

        label += radiance;
        count++;
    }
    if(count == 0u) return false;

    label /= float(count);
    return true;
}

[shader("compute")]
[numthreads(8 , 8 , 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const uint2 size = uint2(NRCGeneralData[0].width , NRCGeneralData[0].height);
    if(any(id.xy >= size)) return;

    uint seed = initSeed(id.xy , generalBuffer.frameIndex);

    const float2 resolution = float2(generalBuffer.resolutionWidth , generalBuffer.resolutionHeight);
    const float2 cellSize = resolution / float2(size);
    const float2 center = (float2(id.xy) + 0.5f) * cellSize;
    const float angle = rand(seed) * 2.0f * PI;
    const float2 rot = float2(cos(angle) , sin(angle));

    const uint buff = (id.x + id.y * size.x) * MOX_NRC_MAX_BOUNCE_COUNT;
    [unroll]
    for(uint i = 0 ; i < MOX_NRC_MAX_BOUNCE_COUNT ; i++)
    {
        TrainingSample s = (TrainingSample)0;
        s.valid = MOX_NRC_NON_VALID_SAMPLE;

        const float2 disk = PoissonDisk[uint(rand(seed) * 100.0f)];
        const float2 offset = float2(disk.x * rot.x - disk.y * rot.y , disk.x * rot.y + disk.y * rot.x) * 0.5f * cellSize;
        const uint2 pixel = uint2(clamp(center + offset , 0.0f , resolution - 1.0f));

        if(pixelCheck[pixel] == COLOR_PIXEL)
        {
            const float3 P = positionImage[pixel].xyz;
            const float3 N = normalImage[pixel].xyz;
            float3 label;
            if(askLabel(P , N , seed , label))
            {
                s.position = P;
                s.normal = N;
                s.radiance = label;
                s.valid = MOX_NRC_VALID_SAMPLE;
            }
        }

        trainingBuffer[buff + i] = s;
    }

    if(all(id.xy == 0))
    {
        NRCGeneralData[0].stepCount += 1;
        NRCGeneralData[0].validCount = 0;
    }
}
