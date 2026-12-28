#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_BUFFERS_INCLUDED 0
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#define MOX_SCENE_IMAGES_INCLUDED 1
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#define MOX_MOSS_INCLUDED 2
#include "../../include/moxSourceCluster/MOSS.hlsl"

// features.viewMOSS 1 : every probe has its own color with a checker of its texels , grey : the texel has no geometry , a white dot : the position of the probe
// features.viewMOSS 2 : the radiance of the texel , without the jitter
// features.viewMOSS 3 : M of the texel . red : short , yellow , green : long ( MOSS_VIEW_MAX_M ) . grey : no geometry
// dark red : the cell has no probe ( black in the history mode , there red is a short history )

// features.viewMOSS 4 : what is missing
//   dark red : no probe , the pool has free slots      orange : no probe , the pool is EMPTY
//   magenta  : no probe , all the hash slots of the key are taken by other probes
//   yellow   : the probe is there , the texel has no geometry
//   blue     : geometry , never updated ( M = 0 )      cyan : updated , but the radiance is black
//   green    : everything is valid

#define MOSS_VIEW_MAX_M 32.0f   // the temporal cap of updateAtlas

#define MOX_MOSS_CASCADE_BLEND 0

[shader("compute")]
[numthreads(8 , 8 , 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint width , height;
    HDRImage.GetDimensions(width , height);
    if(any(id.xy >= uint2(width , height))) return;
    if(pixelCheck[id.xy] != COLOR_PIXEL) return;

    const float3 P = positionImage[id.xy].xyz;
    const float3 N = normalImage[id.xy].xyz;

    const int32_t probeIndex = MOSS::getProbeIndex(P , N);

    if(features.viewMOSS == 4u)
    {
        float3 state = float3(0.0f , 0.6f , 0.0f);
        if(probeIndex < 0)
        {
            const uint32_t freeCount = MOSS::generalBuffer[0].freeCount;
            const bool poolEmpty = freeCount == 0u || freeCount > MOSS::generalBuffer[0].totalProbeCount;
            state = poolEmpty ? float3(1.0f , 0.35f , 0.0f) : float3(0.25f , 0.0f , 0.0f);
            if(MOSS::isHashFull(P , N)) state = float3(0.8f , 0.0f , 0.8f);
        }
        else
        {
            bool inAtlas;
            const int32_t texelIndex = MOSS::getAtlasPixel(P , N , inAtlas);
            if(!inAtlas || MOSS::atlasBuffer[texelIndex].valid == 0u) state = float3(0.8f , 0.8f , 0.0f);
            else
            {
                MOSS::TexelReservoir texel = MOSS::atlasBuffer[texelIndex];
                if(texel.getM() == 0.0f) state = float3(0.0f , 0.0f , 0.8f);
                else if(all(texel.getTexelRadiance() == 0.0f)) state = float3(0.0f , 0.6f , 0.8f);
            }
        }
        HDRImage[id.xy] = float4(state , 1.0f);
        return;
    }

    if(probeIndex < 0)
    {
        // history view : no probe is a grey checkerboard
        const float checker = ((id.x / 8u + id.y / 8u) & 1u) != 0u ? 0.12f : 0.02f;
        HDRImage[id.xy] = features.viewMOSS == 3u ? float4(checker , checker , checker , 1.0f) : float4(0.15f , 0.0f , 0.0f , 1.0f);
        return;
    }

    bool valid;
    const int32_t index = MOSS::getAtlasPixel(P , N , valid);
    const bool hasGeometry = valid && MOSS::atlasBuffer[index].valid != 0u;

    if(features.viewMOSS == 2u)
    {
        // with or without geometry : the same value that askMOSS reads
        float3 radiance = 0.0f;
        #if MOX_MOSS_CASCADE_BLEND == 0
        if(valid)
        {
            MOSS::TexelReservoir texel = MOSS::atlasBuffer[index];
            radiance = texel.getTexelRadiance();
        }
        #else
            // radiance = MOSS::askMOSS(initSeed(id.xy , generalBuffer.frameIndex) , positionImage[id.xy].xyz , normalImage[id.xy].xyz);
        #endif  
        HDRImage[id.xy] = float4(radiance , 1.0f);
        return;
    }

    if(features.viewMOSS == 3u)
    {
        // dark blue : M = 0 , blue : half , white : full history . grey : no geometry
        float3 heat = 0.05f;
        if(hasGeometry)
        {
            MOSS::TexelReservoir texel = MOSS::atlasBuffer[index];
            const float t = saturate(texel.getM() / MOSS_VIEW_MAX_M);
            heat = t < 0.5f ? lerp(float3(0.0f , 0.0f , 0.08f) , float3(0.0f , 0.2f , 1.0f) , t * 2.0f)
                            : lerp(float3(0.0f , 0.2f , 1.0f) , float3(1.0f , 1.0f , 1.0f) , t * 2.0f - 1.0f);
        }
        HDRImage[id.xy] = float4(heat , 1.0f);
        return;
    }

    float3 color = frac(float3(0.1031f , 0.1137f , 0.0973f) * float(probeIndex + 1)) * 0.6f + 0.1f;

    const uint2 texel = MOSS::getTexel(P , N);
    if(((texel.x + texel.y) & 1u) != 0u) color *= 0.7f;
    if(!hasGeometry) color = 0.05f;

    const float cellSize = MOSS::cascadeBuffer[MOSS::getCascadeIndex(P)].cellSize;
    if(length(MOSS::probeBuffer[probeIndex].position - P) < cellSize * 0.08f) color = 1.0f;

    HDRImage[id.xy] = float4(color , 1.0f);
}
