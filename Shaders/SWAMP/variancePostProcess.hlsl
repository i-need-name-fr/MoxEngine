#include "../../include/ShaderStructures/ShaderStructure.h"
#include "../../include/AI/CoopVec.hlsl"
#define MOX_SCENE_IMAGES_INCLUDED 0
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#define MOX_SCENE_BUFFERS_INCLUDED 1
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#include "../../include/moxSourceCluster/IndirectPixels.hlsl"
#define MOX_SWAMP_INCLUDED 2
#include "../../include/AI/SWAMP/SWAMP.hlsl"
#define MOX_NKPD_INCLUDED 3
#include "../../include/AI/NKPD/NKPD.hlsl"
#define MOX_MUD_INCLUDED 4
#include "../../include/AI/MUD/MUD.hlsl"
#if MOX_INDIRECT_POOL_REQUIRED || MOX_SWAMP_TRAINING_REQUIRED
    // the raw indirect is in the pool of JDU
    #define MOX_JDU_INCLUDED 5
    #include "../../include/AI/JDU/JDU.hlsl"
#endif


static const float MAX_HISTORY_FRAMES = 32.0f;
static const float DISOCCLUSION_MIN_DISTANCE = 0.1f;
static const float DISOCCLUSION_RELATIVE = 0.04f;

bool checkDisocclusion(const uint2 currentPixel , const uint2 prevPixel)
{
    const float4 prevPosition = prevPositionImage[prevPixel];
    if(prevPosition.w == 0.0f) return false;   // the sky of the last frame

    const float3 P = positionImage[currentPixel].xyz;
    const float3 N = normalImage[currentPixel].xyz;

    const float viewDistance = length(P - generalBuffer.playerPosition);
    const float planeDistance = abs(dot(prevPosition.xyz - P , N));
    if(planeDistance > max(DISOCCLUSION_MIN_DISTANCE , viewDistance * DISOCCLUSION_RELATIVE)) return false;

    return dot(N , prevNormalImage[prevPixel].xyz) >= 0.7f;
}

// the new moments from the history ( moments , count ) and the value of this frame
void accumulateMoments(const float lum , float2 prevMoments , float prevCount , out float2 moments , out float count)
{
    count = min(prevCount + 1.0f , MAX_HISTORY_FRAMES);
    moments = lerp(prevMoments , float2(lum , lum * lum) , 1.0f / count);   // count = 1 : only this frame
}

void processDiffuse(const uint2 pixel)
{
    if(pixelCheck[pixel] != COLOR_PIXEL)
    {
        AI::SWAMP::diffuseVariance[pixel] = float2(0.0f , 0.0f);
        AI::SWAMP::accumDiffuse[pixel] = float4(0.0f , 0.0f , 0.0f , 0.0f);
        return;
    }

    const uint2 size = directSize();
    const float2 prevUV = (float2(pixel) + 0.5f) / float2(size) + motionVector[pixel];

    float2 prevMoments = float2(0.0f , 0.0f);
    float prevCount = 0.0f;
    float weightSum = 0.0f;

    if(all(prevUV >= 0.0f) && all(prevUV <= 1.0f))
    {
        const float2 grid = prevUV * float2(size) - 0.5f;
        const float2 base = floor(grid);
        const float2 fraction = grid - base;

        [unroll]
        for(int y = 0 ; y < 2 ; y++)
        {
            [unroll]
            for(int x = 0 ; x < 2 ; x++)
            {
                const uint2 tap = uint2(clamp(int2(base) + int2(x , y) , int2(0 , 0) , int2(size) - 1));
                const float weight = (x == 0 ? 1.0f - fraction.x : fraction.x) * (y == 0 ? 1.0f - fraction.y : fraction.y);
                if(!checkDisocclusion(pixel , tap)) continue;

                prevMoments += AI::SWAMP::prevDiffuseVariance[tap] * weight;
                prevCount += AI::SWAMP::prevAccumDiffuse[tap].a * weight;
                weightSum += weight;
            }
        }
    }

    if(weightSum > 1e-3f)
    {
        prevMoments /= weightSum;
        prevCount /= weightSum;
    }
    else
    {
        prevMoments = float2(0.0f , 0.0f);
        prevCount = 0.0f;
    }

    float2 moments;
    float count;
    accumulateMoments(luminance(diffuseImage[pixel].xyz) , prevMoments , prevCount , moments , count);

    AI::SWAMP::diffuseVariance[pixel] = moments;
    AI::SWAMP::accumDiffuse[pixel] = float4(0.0f , 0.0f , 0.0f , count);
}

void processIndirect(const uint2 pixel)
{
    // the pixel of the G buffer that the ray of this indirect pixel was made for
    const uint2 direct = indirectToDirectPixel(pixel , indirectJitter(pixel , generalBuffer.frameIndex));

    if(pixelCheck[direct] != COLOR_PIXEL)
    {
        AI::SWAMP::indirectVariance[pixel] = float2(0.0f , 0.0f);
        AI::SWAMP::accumIndirect[pixel] = float4(0.0f , 0.0f , 0.0f , 0.0f);
        return;
    }

    const uint2 size = indirectSize();
    const float2 prevUV = (float2(pixel) + 0.5f) / float2(size) + motionVector[direct];

    float2 prevMoments = float2(0.0f , 0.0f);
    float prevCount = 0.0f;
    float weightSum = 0.0f;

    if(all(prevUV >= 0.0f) && all(prevUV <= 1.0f))
    {
        const float2 grid = prevUV * float2(size) - 0.5f;
        const float2 base = floor(grid);
        const float2 fraction = grid - base;

        [unroll]
        for(int y = 0 ; y < 2 ; y++)
        {
            [unroll]
            for(int x = 0 ; x < 2 ; x++)
            {
                const uint2 tap = uint2(clamp(int2(base) + int2(x , y) , int2(0 , 0) , int2(size) - 1));
                const float weight = (x == 0 ? 1.0f - fraction.x : fraction.x) * (y == 0 ? 1.0f - fraction.y : fraction.y);
                if(!checkDisocclusion(direct , prevDirectPixelOf(tap))) continue;

                prevMoments += AI::SWAMP::prevIndirectVariance[tap] * weight;
                prevCount += AI::SWAMP::prevAccumIndirect[tap].a * weight;
                weightSum += weight;
            }
        }
    }

    if(weightSum > 1e-3f)
    {
        prevMoments /= weightSum;
        prevCount /= weightSum;
    }
    else
    {
        prevMoments = float2(0.0f , 0.0f);
        prevCount = 0.0f;
    }

    float2 moments;
    float count;
    accumulateMoments(luminance(indirectImage[pixel].xyz) , prevMoments , prevCount , moments , count);

    AI::SWAMP::indirectVariance[pixel] = moments;
    AI::SWAMP::accumIndirect[pixel] = float4(0.0f , 0.0f , 0.0f , count);
}

// the dispatch is by the full resolution , the indirect is processed by the pixels that fit into its size
[shader("compute")]
[numthreads(8 , 8 , 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if(all(id.xy < directSize())) processDiffuse(id.xy);
    if(all(id.xy < indirectSize())) processIndirect(id.xy);
}
