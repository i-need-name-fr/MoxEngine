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

// we need following functions

// read prev data
// read variance
// read history count

/*

NOTE: the data as a prev and current data reads from

diffuseImage as a source
indirectImage with bilinear reading with bilinear reading

sceneImages ( normal , depth , motionVector , ....)

variancePools

*/

float upsampleIndirectVariance(const uint2 directPixel, const bool requiredJitter = true)
{
    const uint2 iSize = indirectSize();
    const uint2 dSize = directSize();
    if(all(iSize == dSize)) return AI::SWAMP::momentsVariance(AI::SWAMP::indirectVariance[directPixel]);

    const float3 P = positionImage[directPixel].xyz;
    const float3 N = normalImage[directPixel].xyz;
    const float tolerance = max(0.05f , length(P - generalBuffer.playerPosition) * 0.02f);

    const float2 gridPosition = (float2(directPixel) + 0.5f) / float2(dSize) * float2(iSize) - 0.5f;
    const float2 base = floor(gridPosition);
    const float2 fraction = gridPosition - base;

    float2 sum = 0.0f;   // the moments : they are upsampled , the variance is taken after
    float weightSum = 0.0f;
    [unroll]
    for(int y = 0 ; y < 2 ; y++)
    {
        [unroll]
        for(int x = 0 ; x < 2 ; x++)
        {
            const int2 tapSigned = clamp(int2(base) + int2(x , y) , int2(0 , 0) , int2(iSize) - 1);
            const uint2 tap = uint2(tapSigned);
            const uint2 tapDirect = indirectToDirectPixel(tap , indirectJitter(tap , generalBuffer.frameIndex));
            if(pixelCheck[tapDirect] != COLOR_PIXEL) continue;

            // the tap REALLY looked at tapDirect ( the jitter ) , not at the centre of its cell : the weight is by that position ( the tent of 1.5 cells , like JDU )
            const float2 realGrid = requiredJitter ? (float2(tapDirect) + 0.5f) / float2(dSize) * float2(iSize) - 0.5f
                                                  : float2(tap);   // static : the centre of the cell , the weights do not flicker
            const float2 tent = saturate(1.0f - abs(realGrid - gridPosition) / 1.5f);
            const float bilinear = tent.x * tent.y;

            const float planeDistance = abs(dot(positionImage[tapDirect].xyz - P , N));
            const float geometry = exp(-2.0f * planeDistance / tolerance) * pow(saturate(dot(N , normalImage[tapDirect].xyz)) , 16.0f);
            const float weight = bilinear * geometry;
            sum += AI::SWAMP::indirectVariance[tap] * weight;
            weightSum += weight;
        }
    }

    if(weightSum < 1e-5f) return AI::SWAMP::momentsVariance(AI::SWAMP::indirectVariance[directToIndirectPixel(directPixel)]);
    return AI::SWAMP::momentsVariance(sum / weightSum);
}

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
void readDiffuse(const uint2 pixel , out float variance , out float3 diffuse)
{
    const uint2 size = directSize();
    variance = 0.0f;
    diffuse = 0.0f;
    [branch] if(any(pixel >= size)) return;
    // if the size is valid , we are going to read 
    diffuse = diffuseImage[pixel].xyz;
    variance = AI::SWAMP::momentsVariance(AI::SWAMP::diffuseVariance[pixel]);
}

void readIndirect(const uint2 pixel , out float variance , out float3 indirect)
{
    const uint2 size = directSize();
    variance = 0.0f;
    indirect = 0.0f;
    [branch] if(any(pixel >= size)) return;
    // we dont need jitter , since it produce even more noise , thats why we want it to be static
    // NOTE: if the image is going to be blurred , im going to set true , since jitter provide with more information about the geometry
    // due to different in size of indirect image
    indirect = upsampleIndirect(pixel , false); 
    variance = upsampleIndirectVariance(pixel , false);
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

float3 compressHDR(const float3 x)
{
    return log2(1.0f + max(x , 0.0f)) * (1.0f / 16.0f);
}

float compressHDR(const float x)
{
    return log2(1.0f + max(x , 0.0f)) * (1.0f / 16.0f);
}

// ---------------------------------------------------------------- the history of the last frame
// pixel : the pixel of this frame , prevPixel : where it was in the last frame ( reprojectHistory )

// the 4 low resolution taps of the last frame around prevPixel and their weights ( the same weights as upsampleIndirectVariance ) , return : the sum of the weights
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

float upsamplePrevIndirectVariance(const uint2 pixel , const uint2 prevPixel , const bool requiredJitter = true)
{
    uint2 taps[4];
    float weights[4];
    const float weightSum = prevIndirectTaps(pixel , prevPixel , requiredJitter , taps , weights);
    if(weightSum < 1e-5f) return 0.0f;

    float2 moments = 0.0f;
    [unroll]
    for(int i = 0 ; i < 4 ; i++) moments += AI::SWAMP::prevIndirectVariance[taps[i]] * weights[i];
    return AI::SWAMP::momentsVariance(moments / weightSum);
}

// rgb : the accumulated indirect , a : the length of the history . no tap of the same surface : all zeros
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

void readPrevDiffuse(const uint2 pixel , const uint2 prevPixel , const bool hasHistory , out float variance , out float3 diffuse , out float count)
{
    variance = 0.0f;
    diffuse = 0.0f;
    count = 0.0f;
    [branch] if(!hasHistory || !checkDisocclusion(pixel , prevPixel)) return;

    const float4 history = AI::SWAMP::prevAccumDiffuse[prevPixel];
    diffuse = history.xyz;
    count = history.a;
    variance = AI::SWAMP::momentsVariance(AI::SWAMP::prevDiffuseVariance[prevPixel]);
}

void readPrevIndirect(const uint2 pixel , const uint2 prevPixel , const bool hasHistory , out float variance , out float3 indirect , out float count)
{
    variance = 0.0f;
    indirect = 0.0f;
    count = 0.0f;
    [branch] if(!hasHistory) return;

    // the same static weights as readIndirect
    const float4 history = upsamplePrevIndirect(pixel , prevPixel , false);
    indirect = history.xyz;
    count = history.a;
    variance = upsamplePrevIndirectVariance(pixel , prevPixel , false);
}

// since now we read all the information we needed

template<typename T>
T differenceBetween(T a , T b)
{
    return (a - b) / max(a + b , 1e-3f);
}

float historyLength(const float count)
{
    return 2.0f / sqrt(count + 1.0f) - 1.0f;
}

void translateFirstLayer(const uint2 pixel)
{
    uint2 prevPixel;
    bool validHistory;
    reprojectHistory(pixel , prevPixel , validHistory);

    float3 diffuse;
    float diffuseVariance;
    readDiffuse(pixel , diffuseVariance , diffuse);

    float3 indirect;
    float indirectVariance;
    readIndirect(pixel , indirectVariance , indirect);

    float diffDiffuse = 1.0f;
    float diffuseCount = 0.0f;
    float indirectCount = 0.0f;
    float diffIndirect = 1.0f;
    float diffVarianceDiffuse = 1.0f;
    float diffVarianceIndirect = 1.0f;

    [branch] if(validHistory)
    {
        float3 prevDiffuse;
        float prevVarianceDiffuse;
        readPrevDiffuse(pixel , prevPixel , validHistory , prevVarianceDiffuse , prevDiffuse , diffuseCount);

        float3 prevIndirect;
        float prevVarianceIndirect;
        readPrevIndirect(pixel , prevPixel , validHistory , prevVarianceIndirect , prevIndirect , indirectCount);

        // count == 0 : disocclusion , the diffs stay 1

        // diffuse and variance diffuse
        [branch] if(diffuseCount > 0.0f)
        {
            diffDiffuse = differenceBetween(luminance(prevDiffuse) , luminance(diffuse));
            diffVarianceDiffuse = differenceBetween(prevVarianceDiffuse , diffuseVariance);
        }

        // indirect and variance indirect
        [branch] if(indirectCount > 0.0f)
        {
            diffIndirect = differenceBetween(luminance(prevIndirect) , luminance(indirect));
            diffVarianceIndirect = differenceBetween(prevVarianceIndirect , indirectVariance);
        }
    }

    const float diffuseLength = historyLength(diffuseCount);
    const float indirectLength = historyLength(indirectCount);
    const float depth = depthImage[pixel];
    const float3 albedo = albedoImage[pixel].xyz;
    const float3 normal = normalImage[pixel].xyz;
    const float motionLength = length(motionVector[pixel]);
    const float distanceToPlayer = length(generalBuffer.playerPosition - positionImage[pixel].xyz);

    // lets probably do it like this , this function will also record the new history based on validness of the history

    const float3 diffuseIn = compressHDR(diffuse);
    const float3 indirectIn = compressHDR(indirect);
    const float depthIn = saturate(log2(1.0f + depth) / log2(1.0f + 100.0f));
    const float distanceIn = saturate(log2(1.0f + distanceToPlayer) / log2(1.0f + 100.0f));
    const float motionIn = log2(1.0f + length(motionVector[pixel] * float2(directSize()))) / log2(1.0f + 32.0f);   // in pixels
    const float validness = (diffuseCount > 0.0f) ? 1.0f : 0.0f;   // 0 : outside of the screen or disocclusion

    float data[24] = {
        diffuseIn.x , diffuseIn.y , diffuseIn.z ,                               // 0 - 2
        indirectIn.x , indirectIn.y , indirectIn.z ,                            // 3 - 5
        compressHDR(diffuseVariance) , compressHDR(indirectVariance) ,          // 6 , 7
        diffVarianceDiffuse , diffVarianceIndirect ,                            // 8 , 9
        diffuseLength , indirectLength ,                                        // 10 , 11
        diffDiffuse , diffIndirect ,                                            // 12 , 13
        depthIn ,                                                               // 14
        normal.x , normal.y , normal.z ,                                        // 15 - 17
        albedo.x , albedo.y , albedo.z ,                                        // 18 - 20
        distanceIn ,                                                            // 21
        validness ,                                                             // 22
        motionIn                                                                // 23
    };

    Coop24 layer = coop::construct24(
        float16_t(data[0]) , float16_t(data[1]) , float16_t(data[2]) , float16_t(data[3]) , float16_t(data[4]) , float16_t(data[5]) ,
        float16_t(data[6]) , float16_t(data[7]) , float16_t(data[8]) , float16_t(data[9]) , float16_t(data[10]) , float16_t(data[11]) ,
        float16_t(data[12]) , float16_t(data[13]) , float16_t(data[14]) , float16_t(data[15]) , float16_t(data[16]) , float16_t(data[17]) ,
        float16_t(data[18]) , float16_t(data[19]) , float16_t(data[20]) , float16_t(data[21]) , float16_t(data[22]) , float16_t(data[23]));
    
    // Out matMulAdd(In input , int inputInterp , [[vk::ext_reference]] uint matrix[1 << 20] , int matrixOffset , int matrixInterp , [[vk::ext_reference]] uint bias[1 << 20] , int biasOffset , int biasInterp , int M , int K , int layout , bool transpose , uint stride , [[vk::ext_literal]] int memoryOperand);
    AI::SWAMP::BufPtr bufWeights = AI::SWAMP::BufPtr(AI::SWAMP::down1PtrBuffer.pWeightBuffer);
    AI::OffsetData offsets = AI::SWAMP::down1OffsetBuffer;
    Coop8 outputResult = coop::matMulAdd<Coop8>(layer , AI::SWAMP::F16 , bufWeights.Get().data , offsets.INFERENCE_W_OFFSET , AI::SWAMP::F16 , bufWeights.Get().data , offsets.BIAS_OFFSET , AI::SWAMP::F16 , 8 , 24 , AI::SWAMP::LAYOUT_INFERENCING_OPTIMAL , false, 24 * 2 , 0 );

    const Coop8 safe = coop::clampFinite(outputResult);
    float z[8];
    [unroll]
    for(uint i = 0 ; i < 8 ; i++) z[i] = float(coop::extractDynamic(safe , int(i)));

    AI::SWAMP::Weights weights = (AI::SWAMP::Weights)0;
    weights.storeZ(z);

    const AI::SWAMP::Cascade cascade = AI::SWAMP::SWAMPCascade[0];
    AI::SWAMP::SWAMPTranslation[cascade.offset + pixel.y * cascade.width + pixel.x] = weights;
}

[shader("compute")]
[numthreads(8 , 8 , 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 size = directSize();
    if(any(id.xy >= size)) return;
    if(pixelCheck[id.xy] != COLOR_PIXEL)
    {
        const AI::SWAMP::Cascade cascade = AI::SWAMP::SWAMPCascade[0];
        AI::SWAMP::SWAMPTranslation[cascade.offset + id.y * cascade.width + id.x] = (AI::SWAMP::Weights)0;
        return;
    }
    translateFirstLayer(id.xy);
}
