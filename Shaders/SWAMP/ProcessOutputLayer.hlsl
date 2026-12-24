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

[[vk::push_constant]]
struct
{
    uint32_t pass;
} push;

#define MOX_SWAMP_DEBUG_NO_ALPHA 1      // 1 : the alpha of the net is ignored , a pure accumulation
#define MOX_SWAMP_DEBUG_NO_FEATURES 0   // 1 : the spatial weights are only from depth and normal
#define MOX_SWAMP_DEBUG_HISTORY 0       // 1 : the length of the history : red is no history , green is the full one ( only with training 0 )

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

    // the plane alone lets a column in front of a wall through : the points themselves have to be near too ( like pointLimit of MUD )
    const float footprint = max(2.0f * viewDistance / (abs(generalBuffer.projOnly[1][1]) * float(directSize().y)) , 1e-5f);
    const float facing = abs(dot(N , (P - generalBuffer.playerPosition) / max(viewDistance , 1e-4f)));
    if(length(prevPosition.xyz - P) > 2.0f * footprint / max(facing , 0.25f)) return false;
    return dot(N , prevNormalImage[prevPixel].xyz) >= 0.7f;
}

#include "../../include/AI/SWAMP/SWAMPHistory.hlsl"

// add here please the difference between casual usage of SWAMP and training ( since each requires different reading )
void readDiffuse(const uint2 pixel , out float3 diffuse)
{
    const uint2 size = directSize();
    diffuse = 0.0f;
    [branch] if(any(pixel >= size)) return;
    // if the size is valid , we are going to read 
    diffuse = diffuseImage[pixel].xyz;
}


static const float DEPTH_SIGMA = 8.0f;
static const float NORMAL_POWER = 128.0f;

// the radius of the disk in pixels , like ReBLUR : by the hit distance ( a near occluder : a sharp shadow , a small radius ) and by the history
static const float SPATIAL_MAX_RADIUS = 32.0f;
static const float SPATIAL_MIN_RADIUS = 2.0f;
static const float MAX_HIT_DISTANCE = 50.0f;
static const float YOUNG_HISTORY = 6.0f;      // a shorter history takes more taps

float spatialRadius(const uint2 pixel , const float historyCount)
{
    // one disk for both signals : the nearer of the two hits . the diffuse without an occluder is 10000
    const float hit = min(min(diffuseDistance[pixel] , indirectDistance[directToIndirectPixel(pixel)]) , MAX_HIT_DISTANCE);
    const float normalizedHit = hit / max(depthImage[pixel].x , 1e-4f);

    // the longer the history , the smaller the radius , but never 0
    const float historyFactor = saturate(1.0f - historyCount / float(MOX_SWAMP_MAX_ACCUMULATED_FRAMES));
    return clamp(normalizedHit * SPATIAL_MAX_RADIUS * lerp(0.25f , 1.0f , historyFactor) , SPATIAL_MIN_RADIUS , SPATIAL_MAX_RADIUS);
}

#define MOX_SWAMP_SPATIAL_TAPS 16       // a young history . the first points of PoissonDisk ( shaderStructure.h )
#define MOX_SWAMP_SPATIAL_OLD_TAPS 4    // from YOUNG_HISTORY frames
// 4 points around the centre : the first 4 of PoissonDisk are mostly on one side
static const float2 SPATIAL_OLD_DISK[MOX_SWAMP_SPATIAL_OLD_TAPS] = {float2(0.35f , 0.0f) , float2(0.0f , 0.6f) , float2(-0.8f , 0.0f) , float2(0.0f , -1.0f)};

void temporalPass(const uint2 pixel)
{
    if(pixelCheck[pixel] != COLOR_PIXEL)
    {
        // the sky : no history , so nothing old stays in the images
        AI::SWAMP::accumDiffuse[pixel] = 0.0f;
        AI::SWAMP::accumIndirect[pixel] = 0.0f;
#if !MOX_SWAMP_TRAINING_REQUIRED
        diffuseHistoryImage[pixel] = 0.0f;
#endif
        return;
    }

#if MOX_SWAMP_DEBUG_NO_ALPHA
    const float2 netAlpha = 0.0f;
#else
    const float2 netAlpha = AI::SWAMP::SWAMPOutput[AI::SWAMP::outputIndex(pixel)].alpha();
#endif

    float3 diffuse;
    readDiffuse(pixel , diffuse);
    // upsampled by the first layer ( ProcessFirstLayer.hlsl )
    float3 indirect = AI::SWAMP::accumIndirect[pixel].xyz;

    float2 prevPosition;
    const bool hasHistory = reprojectPosition(pixel , prevPosition);

    float4 historyDiffuse , historyIndirect;
    readHistory(pixel , prevPosition , hasHistory , historyDiffuse , historyIndirect);

    const float3 prevDiffuse = historyDiffuse.xyz;
    const float3 prevIndirect = historyIndirect.xyz;
    const float countDiffuse = historyDiffuse.a;
    const float countIndirect = historyIndirect.a;

    // the alpha of the net , but not less than the running average 1 / ( count + 1 ) . without history ( count 0 ) it is 1
    const float alphaDiffuse = max(netAlpha.x , 1.0f / (countDiffuse + 1.0f));
    const float alphaIndirect = max(netAlpha.y , 1.0f / (countIndirect + 1.0f));

    diffuse = lerp(prevDiffuse , diffuse , alphaDiffuse);
    indirect = lerp(prevIndirect , indirect , alphaIndirect);

    // a big alpha of the net shortens the history : count = 1 / alpha , capped
    const float minAlpha = 1.0f / float(MOX_SWAMP_MAX_ACCUMULATED_FRAMES);
    AI::SWAMP::accumDiffuse[pixel] = float4(diffuse , 1.0f / max(alphaDiffuse , minAlpha));

    const float4 indirectAccumulated = float4(indirect , 1.0f / max(alphaIndirect , minAlpha));
    AI::SWAMP::accumIndirect[pixel] = indirectAccumulated;

#if !MOX_SWAMP_TRAINING_REQUIRED
    // the length of the history for the other passes ( the shadows of the next frame ) , r : diffuse , g : indirect . in training it is written by ReBLUR
    diffuseHistoryImage[pixel] = float4(1.0f / max(alphaDiffuse , minAlpha) , indirectAccumulated.a , 0.0f , 0.0f);
#endif
}

void spatialPass(const uint2 pixel)
{
    if(pixelCheck[pixel] != COLOR_PIXEL)
    {
        AI::SWAMP::diffuseResult[pixel] = float4(diffuseImage[pixel].xyz , 0.0f);   // the colour of the sky
        AI::SWAMP::indirectResult[pixel] = 0.0f;                                     // the sky has no indirect
        return;
    }

    const float4 centerDiffuse = AI::SWAMP::accumDiffuse[pixel];
    const float4 centerIndirect = AI::SWAMP::accumIndirect[pixel];

    AI::SWAMP::OutputWeights centerWeights = AI::SWAMP::SWAMPOutput[AI::SWAMP::outputIndex(pixel)];
    const float4 centerFeaturesDiffuse = centerWeights.diffuseFeatures();
    const float4 centerFeaturesIndirect = centerWeights.indirectFeatures();

    const float centerDepth = depthImage[pixel].x;
    const float3 centerNormal = normalImage[pixel].xyz;

    const float historyCount = min(centerDiffuse.a , centerIndirect.a);
    const float young = saturate((YOUNG_HISTORY - historyCount) / (YOUNG_HISTORY - 1.0f));
    // the younger the history , the nearer the radius is to the maximal one , whatever the hit distance says
    const float radius = lerp(spatialRadius(pixel , historyCount) , SPATIAL_MAX_RADIUS , young);
    const uint tapCount = young > 0.0f ? MOX_SWAMP_SPATIAL_TAPS : MOX_SWAMP_SPATIAL_OLD_TAPS;

    // the disk turns in every pixel and every frame
    uint seed = initSeed(pixel , generalBuffer.frameIndex);
    float rotationSin , rotationCos;
    sincos(rand(seed) * 6.2831853f , rotationSin , rotationCos);

    float3 sumDiffuse = centerDiffuse.xyz;
    float weightDiffuse = 1.0f;    // the centre : weight 1

    float3 sumIndirect = centerIndirect.xyz;    
    float weightIndirect = 1.0f;

    const int2 size = int2(directSize());

    [unroll] for(uint i = 0 ; i < MOX_SWAMP_SPATIAL_TAPS ; i++)
    {
        if(i >= tapCount) break;
        const float2 disk = young > 0.0f ? PoissonDisk[i] : SPATIAL_OLD_DISK[min(i , MOX_SWAMP_SPATIAL_OLD_TAPS - 1u)];
        const float2 offset = float2(disk.x * rotationCos - disk.y * rotationSin , disk.x * rotationSin + disk.y * rotationCos) * radius;
        const int2 tap = int2(pixel) + int2(round(offset));

        if(any(tap < 0) || any(tap >= size) || all(tap == int2(pixel))) continue;
        AI::SWAMP::OutputWeights tapWeights = AI::SWAMP::SWAMPOutput[AI::SWAMP::outputIndex(tap)];
        const float2 pixelData = tapWeights.unpackDepth();
        const bool isSkybox = pixelData.r != COLOR_PIXEL;

        const float3 normal = tapWeights.unpack(tapWeights.normal);
        const float nDepth = pixelData.g;

        if(isSkybox) continue;

        const float4 diffuseD = centerFeaturesDiffuse - tapWeights.diffuseFeatures();
        const float4 indirectD = centerFeaturesIndirect - tapWeights.indirectFeatures();

        const float depthW = exp(-abs(centerDepth - nDepth) / max(centerDepth , 1e-4f) * DEPTH_SIGMA);
        const float normalW = pow(saturate(dot(centerNormal , normal)) , NORMAL_POWER);

#if MOX_SWAMP_DEBUG_NO_FEATURES
        const float diffuseW = depthW * normalW;
        const float indirectW = depthW * normalW;
#else
        const float diffuseW = depthW * normalW * exp(-dot(diffuseD , diffuseD));
        const float indirectW = depthW * normalW * exp(-dot(indirectD , indirectD));
#endif

        sumDiffuse += diffuseW * AI::SWAMP::accumDiffuse[tap].xyz;
        weightDiffuse += diffuseW;

        sumIndirect += indirectW * AI::SWAMP::accumIndirect[tap].xyz;
        weightIndirect += indirectW;
    }

    AI::SWAMP::diffuseResult[pixel] = float4(sumDiffuse / weightDiffuse , centerDiffuse.a);
    AI::SWAMP::indirectResult[pixel] = float4(sumIndirect / weightIndirect , centerIndirect.a);

#if MOX_SWAMP_DEBUG_HISTORY
    // the shorter of the two histories , from 1 frame to MOX_SWAMP_MAX_ACCUMULATED_FRAMES
    const float historyLength = saturate((min(centerDiffuse.a , centerIndirect.a) - 1.0f) / (float(MOX_SWAMP_MAX_ACCUMULATED_FRAMES) - 1.0f));
    AI::SWAMP::diffuseResult[pixel] = float4(1.0f - historyLength , historyLength , 0.0f , centerDiffuse.a);
    AI::SWAMP::indirectResult[pixel] = float4(0.0f , 0.0f , 0.0f , centerIndirect.a);
#endif
}

[shader("compute")]
[numthreads(8 , 8 , 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if(any(id.xy >= directSize())) return;

    [branch] if(push.pass == 0u) temporalPass(id.xy);
    else spatialPass(id.xy);
}
