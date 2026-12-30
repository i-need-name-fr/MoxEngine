#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_IMAGES_INCLUDED 0
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#define MOX_SCENE_BUFFERS_INCLUDED 1
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#define MOX_MOSS_INCLUDED 2
#include "../../include/moxSourceCluster/MOSS.hlsl"
#include "../../include/moxSourceCluster/IndirectPixels.hlsl"

groupshared MOSS::TexelReservoir reservoirs[64];
static const int32_t probeCountPerRow = MOSS::generalBuffer[0].probePerRow;
static const uint2 atlasSize = uint2(MOSS::generalBuffer[0].width , MOSS::generalBuffer[0].height); // for reading it once

MOSS::TexelReservoir getShape(const uint2 thread , uint32_t probeSlot , bool outOfRange)
{
    MOSS::TexelReservoir a = (MOSS::TexelReservoir)0;
    if(!outOfRange)
    {

        const uint2 probePixel = uint2(probeSlot % probeCountPerRow , probeSlot  / probeCountPerRow) * uint(MOX_MOSS_BASE_BUILD_SIZE);
        const uint2 atlasPixel = probePixel + thread;
        if(all(atlasPixel < atlasSize))
        {
            const int32_t pixel = atlasPixel.x  +atlasPixel.y * atlasSize.x;
            a = MOSS::atlasBuffer[pixel];
        }
    }
    return a;
}

int32_t getProbeSlot(const uint32_t probeIndex , const bool outOfRange)
{

    [branch] if(outOfRange)
    {
        return -1;
    }
    return MOSS::frustumBuffer[probeIndex];
}


[shader("compute")]
[numthreads(64 , 1, 1)] // indirect within those many probes that are on the screen right now
void main(uint3 id : SV_DispatchThreadID , uint3 DTid : SV_GroupThreadID, uint linearThread : SV_GroupIndex)
{
    const bool outOfRange = MOSS::generalBuffer[0].frustumCount <= id.y;
    const int32_t probeSlot = getProbeSlot(id.y , outOfRange);
    const uint2 texel = uint2(linearThread % 8u , linearThread / 8u);
    MOSS::TexelReservoir reservoir = getShape(texel , probeSlot , outOfRange);
    reservoirs[linearThread] = reservoir;
    GroupMemoryBarrierWithGroupSync();

    uint32_t seed = initSeed(id.xy , generalBuffer.frameIndex);
    
    if(outOfRange || !reservoir.valid) return;

    if(reservoir.getM() >= 4.0f) return;

    const float3 N = reservoir.getNormal();
    float3 sum = 0.0f;
    float weightSum = 0.0f;
    for(int32_t y = -2 ; y <= 1 ; y++)
    for(int32_t x = -2 ; x <= 1 ; x++)
    {
        const int2 q = int2(texel) + int2(x , y);
        if(any(q < 0) || any(q >= int(MOX_MOSS_BASE_BUILD_SIZE))) continue;

        const MOSS::TexelReservoir neighbour = reservoirs[q.y * MOX_MOSS_BASE_BUILD_SIZE + q.x];
        if(neighbour.valid == 0u) continue;

        reservoir.update(neighbour , N , sum , weightSum);
    }

    if(reservoir.applySpatial(sum , weightSum , rand(seed)))
    {
        const uint2 atlasPixel = uint2(probeSlot % probeCountPerRow , probeSlot / probeCountPerRow) * uint(MOX_MOSS_BASE_BUILD_SIZE) + texel;
        MOSS::atlasBuffer[atlasPixel.y * atlasSize.x + atlasPixel.x].accumulatedRadiance = reservoir.accumulatedRadiance;

        // a texel without a base has M = 0 , getTexelRadiance reads only the base then
        if(reservoir.getSettedBase() == 0u)
            MOSS::atlasBuffer[atlasPixel.y * atlasSize.x + atlasPixel.x].baseRadiance = reservoir.accumulatedRadiance;
    }
}