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

// two dispatches of this shader , a barrier between them :
//   pass 0 : temporal -> the history ( accumDiffuse , accumIndirect ) and the full resolution indirect for the spatial
//   pass 1 : spatial ( like ReBLUR : a disk of taps , the weights are from the features of the net ) -> diffuseResult , indirectResult
[[vk::push_constant]]
struct
{
    uint32_t pass;
} push;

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

// add here please the difference between casual usage of SWAMP and training ( since each requires different reading )
void readDiffuse(const uint2 pixel , out float3 diffuse)
{
    const uint2 size = directSize();
    diffuse = 0.0f;
    [branch] if(any(pixel >= size)) return;
    // if the size is valid , we are going to read 
    diffuse = diffuseImage[pixel].xyz;
}

void readIndirect(const uint2 pixel , out float3 indirect)
{
    const uint2 size = directSize();
    indirect = 0.0f;
    [branch] if(any(pixel >= size)) return;
    // we dont need jitter , since it produce even more noise , thats why we want it to be static
    // NOTE: if the image is going to be blurred , im going to set true , since jitter provide with more information about the geometry
    // due to different in size of indirect image
    indirect = upsampleIndirect(pixel , false); 
}

void reprojectHistory(const uint2 pixel , out uint2 prevPixel , out bool hasHistory)
{
    hasHistory = false;
    prevPixel = 0;
    const uint2 size = directSize();
    [branch] if(any(pixel >= size)) return;  

    // the motion vector has the motion of the camera and of the objects ( the same as variancePostProcess.hlsl )
    const float2 prevUV = (float2(pixel) + 0.5f) / float2(size) + motionVector[pixel];
    hasHistory = (all(prevUV >= 0.0f) && all(prevUV <= 1.0f));
    if(hasHistory) prevPixel = min(uint2(prevUV * float2(size)) , size - 1u);
}

float prevIndirectTaps(const uint2 pixel , const uint2 prevPixel , const bool requiredJitter , out uint2 taps[4] , out float weights[4])
{
    const uint2 iSize = indirectSize();
    const uint2 dSize = directSize();

    const float3 P = positionImage[pixel].xyz;
    const float3 N = normalImage[pixel].xyz;
    const float tolerance = max(0.05f , length(P - generalBuffer.playerPosition) * 0.02f);

    const float2 gridPosition = (float2(prevPixel) + 0.5f) / float2(dSize) * float2(iSize) - 0.5f;
    const float2 base = floor(gridPosition);

    float weightSum = 0.0f;
    [unroll]
    for(int i = 0 ; i < 4 ; i++)
    {
        const uint2 tap = uint2(clamp(int2(base) + int2(i & 1 , i >> 1) , int2(0 , 0) , int2(iSize) - 1));
        taps[i] = tap;
        weights[i] = 0.0f;

        const uint2 tapDirect = prevDirectPixelOf(tap);
        const float4 tapPosition = prevPositionImage[tapDirect];
        if(tapPosition.w == 0.0f) continue;   // the sky of the last frame

        const float2 realGrid = requiredJitter ? (float2(tapDirect) + 0.5f) / float2(dSize) * float2(iSize) - 0.5f
                                               : float2(tap);
        const float2 tent = saturate(1.0f - abs(realGrid - gridPosition) / 1.5f);

        const float planeDistance = abs(dot(tapPosition.xyz - P , N));
        const float geometry = exp(-2.0f * planeDistance / tolerance) * pow(saturate(dot(N , prevNormalImage[tapDirect].xyz)) , 16.0f);

        weights[i] = tent.x * tent.y * geometry;
        weightSum += weights[i];
    }
    return weightSum;
}

float4 upsamplePrevIndirect(const uint2 pixel , const uint2 prevPixel , const bool requiredJitter = true)
{
    uint2 taps[4];
    float weights[4];
    const float weightSum = prevIndirectTaps(pixel , prevPixel , requiredJitter , taps , weights);
    if(weightSum < 1e-5f) return 0.0f;

    float4 sum = 0.0f;
    [unroll]
    for(int i = 0 ; i < 4 ; i++) sum += AI::SWAMP::prevAccumIndirect[taps[i]] * weights[i];
    return sum / weightSum;
}

void readPrevDiffuse(const uint2 pixel , const uint2 prevPixel , const bool hasHistory , out float3 diffuse , out float count)
{
    diffuse = 0.0f;
    count = 0.0f;
    [branch] if(!hasHistory || !checkDisocclusion(pixel , prevPixel)) return;

    const float4 history = AI::SWAMP::prevAccumDiffuse[prevPixel];
    diffuse = history.xyz;
    count = history.a;
}

void readPrevIndirect(const uint2 pixel , const uint2 prevPixel , const bool hasHistory , out float3 indirect , out float count)
{
    indirect = 0.0f;
    count = 0.0f;
    [branch] if(!hasHistory) return;

    // the same static weights as readIndirect
    const float4 history = upsamplePrevIndirect(pixel , prevPixel , false);
    indirect = history.xyz;
    count = history.a;
}

// accumIndirect has the size of the indirect image : only the pixel that the indirect pixel looks at writes it
void writeIndirectHistory(const uint2 pixel , const float4 value)
{
    const uint2 iPixel = directToIndirectPixel(pixel);
    const uint2 owner = indirectToDirectPixel(iPixel , indirectJitter(iPixel , generalBuffer.frameIndex));
    if(all(owner == pixel)) AI::SWAMP::accumIndirect[iPixel] = value;
}

static const float DEPTH_SIGMA = 8.0f;
static const float NORMAL_POWER = 128.0f;

// the radius of the disk in pixels : SPATIAL_MAX_RADIUS up to SPATIAL_REFERENCE_DISTANCE , further it is 1 / distance ( the same size in the world )
static const float SPATIAL_MAX_RADIUS = 16.0f;
static const float SPATIAL_MIN_RADIUS = 2.0f;
static const float SPATIAL_REFERENCE_DISTANCE = 3.0f;

#define MOX_SWAMP_SPATIAL_TAPS 8

static const float2 SPATIAL_DISK[MOX_SWAMP_SPATIAL_TAPS] =
{
    float2(-0.613f , 0.617f) , float2( 0.170f , -0.040f) , float2( 0.791f , 0.194f) , float2(-0.299f , -0.791f) ,
    float2( 0.645f , -0.694f) , float2(-0.817f , -0.271f) , float2( 0.345f , 0.827f) , float2(-0.109f , 0.349f)
};

void temporalPass(const uint2 pixel)
{
    if(pixelCheck[pixel] != COLOR_PIXEL)
    {
        // the sky : no history , so nothing old stays in the images
        AI::SWAMP::accumDiffuse[pixel] = 0.0f;
        writeIndirectHistory(pixel , 0.0f);
        AI::SWAMP::prevIndirectResult[pixel] = 0.0f;
        return;
    }

    const float2 netAlpha = AI::SWAMP::SWAMPOutput[AI::SWAMP::outputIndex(pixel)].alpha();

    float3 diffuse , indirect;
    readDiffuse(pixel , diffuse);
    readIndirect(pixel , indirect);

    uint2 prevPixel;
    bool hasHistory;
    reprojectHistory(pixel , prevPixel , hasHistory);

    float3 prevDiffuse , prevIndirect;
    float countDiffuse , countIndirect;
    readPrevDiffuse(pixel , prevPixel , hasHistory , prevDiffuse , countDiffuse);
    readPrevIndirect(pixel , prevPixel , hasHistory , prevIndirect , countIndirect);

    // the alpha of the net , but not less than the running average 1 / ( count + 1 ) . without history ( count 0 ) it is 1
    const float alphaDiffuse = max(netAlpha.x , 1.0f / (countDiffuse + 1.0f));
    const float alphaIndirect = max(netAlpha.y , 1.0f / (countIndirect + 1.0f));

    diffuse = lerp(prevDiffuse , diffuse , alphaDiffuse);
    indirect = lerp(prevIndirect , indirect , alphaIndirect);

    // a big alpha of the net shortens the history : count = 1 / alpha , capped
    const float minAlpha = 1.0f / float(MOX_SWAMP_MAX_ACCUMULATED_FRAMES);
    AI::SWAMP::accumDiffuse[pixel] = float4(diffuse , 1.0f / max(alphaDiffuse , minAlpha));

    const float4 indirectAccumulated = float4(indirect , 1.0f / max(alphaIndirect , minAlpha));
    writeIndirectHistory(pixel , indirectAccumulated);
    // prevIndirectResult is free ( the result of the last frame is not read ) : the full resolution input of the spatial
    AI::SWAMP::prevIndirectResult[pixel] = indirectAccumulated;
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
    const float4 centerIndirect = AI::SWAMP::prevIndirectResult[pixel];

    AI::SWAMP::OutputWeights centerWeights = AI::SWAMP::SWAMPOutput[AI::SWAMP::outputIndex(pixel)];
    const float4 centerFeaturesDiffuse = centerWeights.diffuseFeatures();
    const float4 centerFeaturesIndirect = centerWeights.indirectFeatures();

    const float centerDepth = depthImage[pixel].x;
    const float3 centerNormal = normalImage[pixel].xyz;

    const float viewDistance = length(positionImage[pixel].xyz - generalBuffer.playerPosition);
    const float radius = clamp(SPATIAL_MAX_RADIUS * SPATIAL_REFERENCE_DISTANCE / max(viewDistance , SPATIAL_REFERENCE_DISTANCE) , SPATIAL_MIN_RADIUS , SPATIAL_MAX_RADIUS);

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
        const float2 disk = SPATIAL_DISK[i];
        const float2 offset = float2(disk.x * rotationCos - disk.y * rotationSin , disk.x * rotationSin + disk.y * rotationCos) * radius;
        const int2 tap = int2(pixel) + int2(round(offset));

        if(any(tap < 0) || any(tap >= size) || all(tap == int2(pixel))) continue;
        if(pixelCheck[tap] != COLOR_PIXEL) continue;

        AI::SWAMP::OutputWeights tapWeights = AI::SWAMP::SWAMPOutput[AI::SWAMP::outputIndex(tap)];
        const float4 diffuseD = centerFeaturesDiffuse - tapWeights.diffuseFeatures();
        const float4 indirectD = centerFeaturesIndirect - tapWeights.indirectFeatures();

        const float depthW = exp(-abs(centerDepth - depthImage[tap].x) / max(centerDepth , 1e-4f) * DEPTH_SIGMA);
        const float normalW = pow(saturate(dot(centerNormal , normalImage[tap].xyz)) , NORMAL_POWER);

        const float diffuseW = depthW * normalW * exp(-dot(diffuseD , diffuseD));
        const float indirectW = depthW * normalW * exp(-dot(indirectD , indirectD));

        sumDiffuse += diffuseW * AI::SWAMP::accumDiffuse[tap].xyz;
        weightDiffuse += diffuseW;

        sumIndirect += indirectW * AI::SWAMP::prevIndirectResult[tap].xyz;
        weightIndirect += indirectW;
    }

    AI::SWAMP::diffuseResult[pixel] = float4(sumDiffuse / weightDiffuse , centerDiffuse.a);
    AI::SWAMP::indirectResult[pixel] = float4(sumIndirect / weightIndirect , centerIndirect.a);
}

[shader("compute")]
[numthreads(8 , 8 , 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if(any(id.xy >= directSize())) return;

    [branch] if(push.pass == 0u) temporalPass(id.xy);
    else spatialPass(id.xy);
}
