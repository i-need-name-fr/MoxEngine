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
    uint32_t layer;
} push;

static const float GRADIENT_LIMIT = 30000.0f;        // dz is stored as half

void readSlotGradient(const uint slot , const int2 pixel , out float dz[8])
{
    dz = (float[8])0;
    const AI::SWAMP::Cascade c = AI::SWAMP::SWAMPCascade[slot];
    if(any(pixel < int2(0 , 0)) || any(pixel >= int2(int(c.width) , int(c.height)))) return;
    AI::SWAMP::Weights w = AI::SWAMP::SWAMPTranslation[c.offset + uint(pixel.y) * c.width + uint(pixel.x)];
    w.getDZ(dz);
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

    // the plane alone lets a column in front of a wall through : the points themselves have to be near too ( like pointLimit of MUD )
    const float footprint = max(2.0f * viewDistance / (abs(generalBuffer.projOnly[1][1]) * float(directSize().y)) , 1e-5f);
    const float facing = abs(dot(N , (P - generalBuffer.playerPosition) / max(viewDistance , 1e-4f)));
    if(length(prevPosition.xyz - P) > 2.0f * footprint / max(facing , 0.25f)) return false;
    return dot(N , prevNormalImage[prevPixel].xyz) >= 0.7f;
}

// the raw indirect of the copy , the same weights as upsampleIndirect( pixel , false ) of the forward ( ReBLUR has already cleaned indirectImage )
float3 upsampleRawIndirect(const uint2 directPixel)
{
    const uint2 iSize = indirectSize();
    const uint2 dSize = directSize();
    if(all(iSize == dSize)) return AI::SWAMP::prevAccumIndirect[directPixel].xyz;

    const float3 P = positionImage[directPixel].xyz;
    const float3 N = normalImage[directPixel].xyz;
    const float tolerance = max(0.05f , length(P - generalBuffer.playerPosition) * 0.02f);

    const float2 gridPosition = (float2(directPixel) + 0.5f) / float2(dSize) * float2(iSize) - 0.5f;
    const float2 base = floor(gridPosition);

    float3 sum = 0.0f;
    float weightSum = 0.0f;
    [unroll]
    for(int y = 0 ; y < 2 ; y++)
    {
        [unroll]
        for(int x = 0 ; x < 2 ; x++)
        {
            const uint2 tap = uint2(clamp(int2(base) + int2(x , y) , int2(0 , 0) , int2(iSize) - 1));
            const uint2 tapDirect = indirectToDirectPixel(tap , indirectJitter(tap , generalBuffer.frameIndex));
            if(pixelCheck[tapDirect] != COLOR_PIXEL) continue;

            const float2 tent = saturate(1.0f - abs(float2(tap) - gridPosition) / 1.5f);
            const float planeDistance = abs(dot(positionImage[tapDirect].xyz - P , N));
            const float geometry = exp(-2.0f * planeDistance / tolerance) * pow(saturate(dot(N , normalImage[tapDirect].xyz)) , 16.0f);
            const float weight = tent.x * tent.y * geometry;
            sum += AI::SWAMP::prevAccumIndirect[tap].xyz * weight;
            weightSum += weight;
        }
    }

    if(weightSum < 1e-5f) return AI::SWAMP::prevAccumIndirect[directToIndirectPixel(directPixel)].xyz;
    return sum / weightSum;
}

// the raw signal of the frame : SWAMP/copyRaw.hlsl has saved it before ReBLUR ( the teacher ) cleaned the images
void readDiffuse(const uint2 pixel , out float variance , out float3 diffuse)
{
    const uint2 size = directSize();
    variance = 0.0f;
    diffuse = 0.0f;
    [branch] if(any(pixel >= size)) return;
    // if the size is valid , we are going to read 
    diffuse = AI::SWAMP::prevAccumDiffuse[pixel].xyz;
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
    indirect = upsampleRawIndirect(pixel);
    variance = AI::SWAMP::momentsVariance(AI::SWAMP::indirectVariance[pixel]);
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

void readPrevDiffuse(const uint2 pixel , const uint2 prevPixel , const bool hasHistory , out float variance , out float3 diffuse , out float count)
{
    variance = 0.0f;
    diffuse = 0.0f;
    count = 0.0f;
    [branch] if(!hasHistory || !checkDisocclusion(pixel , prevPixel)) return;

    const float4 history = AI::SWAMP::prevDiffuseResult[prevPixel];
    diffuse = history.xyz;
    count = history.a;
    variance = AI::SWAMP::momentsVariance(AI::SWAMP::prevDiffuseVariance[prevPixel]);
}

void readPrevIndirect(const uint2 pixel , const uint2 prevPixel , const bool hasHistory , out float variance , out float3 indirect , out float count)
{
    variance = 0.0f;
    indirect = 0.0f;
    count = 0.0f;
    [branch] if(!hasHistory || !checkDisocclusion(pixel , prevPixel)) return;

    const float4 history = AI::SWAMP::prevIndirectResult[prevPixel];   // the full resolution : rgb the history , a its length
    indirect = history.xyz;
    count = history.a;
    variance = AI::SWAMP::momentsVariance(AI::SWAMP::prevIndirectVariance[prevPixel]);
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

float clampFiniteFloat(const float x)
{
    return isfinite(x) ? clamp(x , -float(coop::FP16_SAFE_LIMIT) , float(coop::FP16_SAFE_LIMIT)) : 0.0f;
}

Coop8 floatsToCoop8(const float h[8])
{
    return coop::construct8(float16_t(clampFiniteFloat(h[0])) , float16_t(clampFiniteFloat(h[1])) , float16_t(clampFiniteFloat(h[2])) , float16_t(clampFiniteFloat(h[3])) , float16_t(clampFiniteFloat(h[4])) , float16_t(clampFiniteFloat(h[5])) , float16_t(clampFiniteFloat(h[6])) , float16_t(clampFiniteFloat(h[7])));
}

Coop8 weightsToCoop8(AI::MUD::Weights w)
{
    float h[8];
    w.getZ(h);
    return floatsToCoop8(h);
}

Coop8 weightsToCoop8(AI::SWAMP::Weights w)
{
    float h[8];
    w.getZ(h);
    return floatsToCoop8(h);
}

void process1(uint2 pixel)
{

    AI::SWAMP::BufPtr grads = AI::SWAMP::BufPtr(AI::SWAMP::down1PtrBuffer.pGradBuffer);
    const int f16 = AI::NKPD::NP_F16;

    const bool inside = all(pixel < directSize());
    const bool sky = !inside || pixelCheck[min(pixel , directSize() - 1u)] != COLOR_PIXEL;
    
    if(sky || !inside) return;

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

    float h[8];
    readSlotGradient(0 , pixel , h);
    Coop8 dz1 = floatsToCoop8(h);

    coop::outerProduct(grads.Get().data , 0 , dz1 , layer , AI::SWAMP::LAYOUT_TRAINING_OPTIMAL , f16 , 24 * 2);
    coop::reduceSum(grads.Get().data , int(AI::SWAMP::down1OffsetBuffer.BIAS_GRAD_OFFSET) , dz1);
}

int2 windowOffset(const uint n)
{
    return int2(int(n % 3u) - 1 , int(n / 3u) - 1);
}

#define COOP8_COMPONENTS(v) coop::extractDynamic(v , 0) , coop::extractDynamic(v , 1) , coop::extractDynamic(v , 2) , coop::extractDynamic(v , 3) , coop::extractDynamic(v , 4) , coop::extractDynamic(v , 5) , coop::extractDynamic(v , 6) , coop::extractDynamic(v , 7)
Coop72 buildCoop72(const Coop8 window[9])
{
    return coop::construct72(COOP8_COMPONENTS(window[0]) , COOP8_COMPONENTS(window[1]) , COOP8_COMPONENTS(window[2]) ,
                              COOP8_COMPONENTS(window[3]) , COOP8_COMPONENTS(window[4]) , COOP8_COMPONENTS(window[5]) ,
                              COOP8_COMPONENTS(window[6]) , COOP8_COMPONENTS(window[7]) , COOP8_COMPONENTS(window[8]));
}
#undef COOP8_COMPONENTS

// 2

Coop72 layer2Input(const int2 r)
{
    Coop8 inputs[9];
    [unroll]
    for(uint i = 0 ; i < 9 ; i++)
    {
        float h[8];
        const int2 pixel = r + windowOffset(i);
        AI::SWAMP::readDownscale(pixel , 1u , h);
        inputs[i] = floatsToCoop8(h);
    }
    return buildCoop72(inputs);
}

void layer2InputGradient(const int2 m , out float dh[8])
{
    AI::SWAMP::BufPtr weights = AI::SWAMP::BufPtr(AI::SWAMP::down2PtrBuffer.pWeightBuffer);
    const int f16 = AI::NKPD::NP_F16;
    dh = (float[8])0;

    [unroll]
    for(uint n = 0 ; n < 9 ; n++)
    {
        const int2 offset = windowOffset(n);
        float dz[8];
        readSlotGradient(1u , m + offset , dz);

        const Coop72 dInput = coop::matMul<Coop72>(floatsToCoop8(dz) , f16 , weights.Get().data , int(AI::SWAMP::down2OffsetBuffer.TRAINING_W_OFFSET) , f16 , 72 , 8 , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , true , 72 * 2 , 0);
        const uint tap = uint((1 - offset.y) * 3 + (1 - offset.x));
        [unroll]
        for(uint k = 0 ; k < 8 ; k++) dh[k] += float(coop::extractDynamic(dInput , int(tap * 8u + k)));
    }
}

// 3

Coop72 layer3Input(const int2 r)
{
    Coop8 inputs[9];
    [unroll]
    for(uint i = 0 ; i < 9 ; i++)
    {
        float h[8];
        const int2 pixel = r + windowOffset(i);
        AI::SWAMP::readDownscale(pixel , 2u , h);
        inputs[i] = floatsToCoop8(h);
    }
    return buildCoop72(inputs);
}

void layer3InputGradient(const int2 m , out float dh[8])
{
    AI::SWAMP::BufPtr weights = AI::SWAMP::BufPtr(AI::SWAMP::down3PtrBuffer.pWeightBuffer);
    const int f16 = AI::NKPD::NP_F16;
    dh = (float[8])0;

    [unroll]
    for(uint n = 0 ; n < 9 ; n++)
    {
        const int2 offset = windowOffset(n);
        float dz[8];
        readSlotGradient(2u , m + offset , dz);

        const Coop72 dInput = coop::matMul<Coop72>(floatsToCoop8(dz) , f16 , weights.Get().data , int(AI::SWAMP::down3OffsetBuffer.TRAINING_W_OFFSET) , f16 , 72 , 8 , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , true , 72 * 2 , 0);
        const uint tap = uint((1 - offset.y) * 3 + (1 - offset.x));
        [unroll]
        for(uint k = 0 ; k < 8 ; k++) dh[k] += float(coop::extractDynamic(dInput , int(tap * 8u + k)));
    }
}

// 4

Coop72 layer4Input(const int2 r)
{
    Coop8 inputs[9];
    [unroll]
    for(uint i = 0 ; i < 9 ; i++)
    {
        float h[8];
        const int2 pixel = r + windowOffset(i);
        AI::SWAMP::readUpscale(pixel , 3u , h);
        inputs[i] = floatsToCoop8(h);

        const AI::SWAMP::Cascade skipCas = AI::SWAMP::SWAMPCascade[1];
        if(all(pixel >= int2(0 , 0)) && all(pixel < int2(int(skipCas.width) , int(skipCas.height))))
        {
            const Coop8 skip = coop::leakyRelu(weightsToCoop8(AI::SWAMP::SWAMPTranslation[skipCas.offset + uint(pixel.y) * skipCas.width + uint(pixel.x)]));
            inputs[i] = coop::add(skip , inputs[i]);
        }
    }
    return buildCoop72(inputs);
}

// dh of the INPUT of the layer 5 in the pixel r ( the 8 numbers ) : the sum over the 9 pixels p whose windows have r : the tap of W^T * dz5( p ) . dz5 is in the slot z5
void layer4InputGradient(const int2 r , out float dh[8])
{
    AI::SWAMP::BufPtr weights = AI::SWAMP::BufPtr(AI::SWAMP::up1PtrBuffer.pWeightBuffer);
    const int f16 = AI::NKPD::NP_F16;
    dh = (float[8])0;

    [unroll]
    for(uint n = 0 ; n < 9 ; n++)
    {
        const int2 offset = windowOffset(n);
        float dz[8];
        readSlotGradient(3u , r + offset , dz);

        const Coop72 dInput = coop::matMul<Coop72>(floatsToCoop8(dz) , f16 , weights.Get().data , int(AI::SWAMP::up1OffsetBuffer.TRAINING_W_OFFSET) , f16 , 72 , 8 , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , true , 72 * 2 , 0);
        const uint tap = uint((1 - offset.y) * 3 + (1 - offset.x));
        [unroll]
        for(uint k = 0 ; k < 8 ; k++) dh[k] += float(coop::extractDynamic(dInput , int(tap * 8u + k)));
    }
}

void process4(uint2 id)
{
    AI::SWAMP::BufPtr grads = AI::SWAMP::BufPtr(AI::SWAMP::up1PtrBuffer.pGradBuffer);
    float center[8];
    readSlotGradient(3u , id , center);
    const Coop8 dz5 = floatsToCoop8(center);
    const Coop72 x = layer4Input(id);
    coop::outerProduct(grads.Get().data , 0 , dz5 , x , AI::SWAMP::LAYOUT_TRAINING_OPTIMAL , AI::SWAMP::F16 , 72 * 2);
    coop::reduceSum(grads.Get().data , int(AI::SWAMP::up1OffsetBuffer.BIAS_GRAD_OFFSET) , dz5);

    const AI::SWAMP::Cascade current = AI::SWAMP::SWAMPCascade[3];
    const AI::SWAMP::Cascade src = AI::SWAMP::SWAMPCascade[2];

    const uint2 groupBase = id & ~7u; // if it cannot be divided by 8
    if(any(groupBase >= uint2(src.width , src.height))) return;

    const int2 q = int2(id);
    const float2 ratio = float2(float(src.width) / float(current.width) , float(src.height) / float(current.height));
    const int2 start = int2(floor((float2(q) - 0.5f) / ratio - 0.5f)) + 1; // q ( pixel of the layer 3 ) -> first pixel r of the layer 4 which reads it

    float accumulated[8] = (float[8])0;
    [loop]
    for(int32_t y = 0 ; y < 2 * AI::SWAMP::POOL ; y++)
    [loop]
    for(int32_t x = 0 ; x < 2 * AI::SWAMP::POOL ; x++)
    {
        const int2 r = start + int2(x ,y ); // we are looking for neighbours of layer 4
        float weight = 0.0f;
        if(all(r >= int2(0 , 0)) && all(r < int2(int(current.width) , int(current.height))))
        {
            const float2 gridPosition = (float2(r) + 0.5f) * ratio - 0.5f; // pixel of the prev layer
            const float2 base = floor(gridPosition);
            const float2 fraction = gridPosition - base;
            [unroll]
            for(int32_t i = 0 ; i < 4 ; i++)
            {
                const int2 offset = int2(int(i & 1u) , int(i >> 1u));
                const int2 tap = clamp(int2(base) + offset , int2(0 , 0) , int2(int(src.width) - 1 , int(src.height) - 1));
                if(all(tap == q)) weight += (offset.x == 0 ? 1.0f - fraction.x : fraction.x) * (offset.y == 0 ? 1.0f - fraction.y : fraction.y);
            }
        }

        float dh[8];
        layer4InputGradient(r , dh);   // every thread of the wave goes through it ( the cooperative vector )
        [unroll]
        for(uint k = 0 ; k < 8 ; k++) accumulated[k] += weight * dh[k];
    }

    if(any(id >= uint2(src.width , src.height))) return;

    const uint index = src.offset + id.y * src.width + id.x;
    AI::SWAMP::Weights w = AI::SWAMP::SWAMPTranslation[index];
    float z[8];
    w.getZ(z);
    float dz4[8];
    [unroll]
    for(uint k = 0 ; k < 8 ; k++)
    {
        const float gate = z[k] > 0.0f ? 1.0f : AI::MUD::LEAKY_SLOPE;
        dz4[k] = isfinite(accumulated[k]) ? clamp(accumulated[k] * gate , -GRADIENT_LIMIT , GRADIENT_LIMIT) : 0.0f;
    }
    w.storeDZ(dz4);
    AI::SWAMP::SWAMPTranslation[index] = w;
}


// 5

Coop72 layer5Input(const int2 r)
{
    Coop8 inputs[9];
    [unroll]
    for(uint32_t i = 0; i < 9 ; i++)
    {
        float h[8];
        const int2 pixel = r + windowOffset(i);
        AI::SWAMP::readUpscale(pixel , 4u , h);
        inputs[i] = floatsToCoop8(h);
        const AI::SWAMP::Cascade skipCas = AI::SWAMP::SWAMPCascade[0];
        if(all(pixel >= int2(0 , 0)) && all(pixel < int2(int(skipCas.width) , int(skipCas.height))))
        {
            const Coop8 skip = coop::leakyRelu(weightsToCoop8(AI::SWAMP::SWAMPTranslation[skipCas.offset + uint(pixel.y) * skipCas.width + uint(pixel.x)]));
            inputs[i] = coop::add(skip , inputs[i]);
        }
    }

    return buildCoop72(inputs);
}

// dh of the INPUT of the layer 5 in the pixel r ( the 8 numbers ) : the sum over the 9 pixels p whose windows have r : the tap of W^T * dz5( p ) . dz5 is in the slot z5
void layer5InputGradient(const int2 r , out float dh[8])
{
    AI::SWAMP::BufPtr weights = AI::SWAMP::BufPtr(AI::SWAMP::up2PtrBuffer.pWeightBuffer);
    const int f16 = AI::NKPD::NP_F16;
    dh = (float[8])0;

    [unroll]
    for(uint n = 0 ; n < 9 ; n++)
    {
        const int2 offset = windowOffset(n);
        float dz[8];
        readSlotGradient(4u , r + offset , dz);

        const Coop72 dInput = coop::matMul<Coop72>(floatsToCoop8(dz) , f16 , weights.Get().data , int(AI::SWAMP::up2OffsetBuffer.TRAINING_W_OFFSET) , f16 , 72 , 8 , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , true , 72 * 2 , 0);
        const uint tap = uint((1 - offset.y) * 3 + (1 - offset.x));
        [unroll]
        for(uint k = 0 ; k < 8 ; k++) dh[k] += float(coop::extractDynamic(dInput , int(tap * 8u + k)));
    }
}


void process5(uint2 id)
{
    AI::SWAMP::BufPtr grads = AI::SWAMP::BufPtr(AI::SWAMP::up2PtrBuffer.pGradBuffer);
    float center[8];
    readSlotGradient(4u , id , center);
    const Coop8 dz5 = floatsToCoop8(center);
    const Coop72 x = layer5Input(id);
    coop::outerProduct(grads.Get().data , 0 , dz5 , x , AI::SWAMP::LAYOUT_TRAINING_OPTIMAL , AI::SWAMP::F16 , 72 * 2);
    coop::reduceSum(grads.Get().data , int(AI::SWAMP::up2OffsetBuffer.BIAS_GRAD_OFFSET) , dz5);

    const AI::SWAMP::Cascade current = AI::SWAMP::SWAMPCascade[4];
    const AI::SWAMP::Cascade src = AI::SWAMP::SWAMPCascade[3];

    const uint2 groupBase = id & ~7u; // if it cannot be divided by 8
    if(any(groupBase >= uint2(src.width , src.height))) return;

    const int2 q = int2(id);
    const float2 ratio = float2(float(src.width) / float(current.width) , float(src.height) / float(current.height));
    const int2 start = int2(floor((float2(q) - 0.5f) / ratio - 0.5f)) + 1; // q ( pixel of the layer 4 ) -> first pixel r of the layer 5 which reads it

    float accumulated[8] = (float[8])0;
    [loop]
    for(int32_t y = 0 ; y < 2 * AI::SWAMP::POOL ; y++)
    [loop]
    for(int32_t x = 0 ; x < 2 * AI::SWAMP::POOL ; x++)
        {
        const int2 r = start + int2(x ,y ); // we are looking for neighbours of layer 4
        float weight = 0.0f;
        if(all(r >= int2(0 , 0)) && all(r < int2(int(current.width) , int(current.height))))
        {
            const float2 gridPosition = (float2(r) + 0.5f) * ratio - 0.5f; // pixel of the prev layer
            const float2 base = floor(gridPosition);
            const float2 fraction = gridPosition - base;
            [unroll]
            for(int32_t i = 0 ; i < 4 ; i++)
            {
                const int2 offset = int2(int(i & 1u) , int(i >> 1u));
                const int2 tap = clamp(int2(base) + offset , int2(0 , 0) , int2(int(src.width) - 1 , int(src.height) - 1));
                if(all(tap == q)) weight += (offset.x == 0 ? 1.0f - fraction.x : fraction.x) * (offset.y == 0 ? 1.0f - fraction.y : fraction.y);
            }
        }

        float dh[8];
        layer5InputGradient(r , dh);   // every thread of the wave goes through it ( the cooperative vector )
        [unroll]
        for(uint k = 0 ; k < 8 ; k++) accumulated[k] += weight * dh[k];
    }

    if(any(id >= uint2(src.width , src.height))) return;

    const uint index = src.offset + id.y * src.width + id.x;
    AI::SWAMP::Weights w = AI::SWAMP::SWAMPTranslation[index];
    float z[8];
    w.getZ(z);
    float dz4[8];
    [unroll]
    for(uint k = 0 ; k < 8 ; k++)
    {
        const float gate = z[k] > 0.0f ? 1.0f : AI::MUD::LEAKY_SLOPE;
        dz4[k] = isfinite(accumulated[k]) ? clamp(accumulated[k] * gate , -GRADIENT_LIMIT , GRADIENT_LIMIT) : 0.0f;
    }
    w.storeDZ(dz4);
    AI::SWAMP::SWAMPTranslation[index] = w;
}

void process2(const uint2 id)
{
    AI::SWAMP::BufPtr grads = AI::SWAMP::BufPtr(AI::SWAMP::down2PtrBuffer.pGradBuffer);
    float dz2[8];
    readSlotGradient(1 , id , dz2);
    const Coop8 dz = floatsToCoop8(dz2);
    const Coop72 x = layer2Input(id);
    coop::outerProduct(grads.Get().data , 0 , dz , x , AI::SWAMP::LAYOUT_TRAINING_OPTIMAL , AI::SWAMP::F16 , 72 * 2);
    coop::reduceSum(grads.Get().data , int(AI::SWAMP::down2OffsetBuffer.BIAS_GRAD_OFFSET) , dz);

    const AI::SWAMP::Cascade z2 = AI::SWAMP::SWAMPCascade[0];

    int2 p = id;
    int2 m = p / AI::SWAMP::POOL;
    float dh2[8];
    float dh5[8];
    layer2InputGradient( m ,dh2);
    layer5InputGradient(p , dh5);

    if(any(id >= uint2(z2.width , z2.height))) return;
    float count = 0.0f;

    [unroll]
    for(uint32_t i = 0 ; i < AI::SWAMP::POOL_AREA ; i++)
    {
        const int2 tap = m * int(AI::MUD::POOL) + int2(int(i % AI::MUD::POOL) , int(i / AI::MUD::POOL));
        if(all(tap < int2(int(z2.width) , int(z2.height)))) count += 1.0f;   
    }

    const float inversed = count > 0.0f ? 1.0f / count : 0.0f;
    const uint index = z2.offset + id.y * z2.width + id.x;
    AI::SWAMP::Weights w = AI::SWAMP::SWAMPTranslation[index];
    float z[8];
    w.getZ(z);

    float weights[8];

    [unroll]
    for(uint32_t i = 0 ; i < 8 ; i++)
    {
        const float sum = inversed * dh2[i] + dh5[i];
        const float gate = z[i] > 0.0f ? 1.0f : AI::SWAMP::LEAKY_SLOPE;
        weights[i] = isfinite(sum) ? clamp(sum * gate , -GRADIENT_LIMIT , GRADIENT_LIMIT) : 0.0f;
    }

    w.storeDZ(weights);
    AI::SWAMP::SWAMPTranslation[index] = w;
}

void process3(const uint2 id)
{
    AI::SWAMP::BufPtr grads = AI::SWAMP::BufPtr(AI::SWAMP::down3PtrBuffer.pGradBuffer);
    float dz2[8];
    readSlotGradient(2 , id , dz2);
    const Coop8 dz = floatsToCoop8(dz2);
    const Coop72 x = layer3Input(id);
    coop::outerProduct(grads.Get().data , 0 , dz , x , AI::SWAMP::LAYOUT_TRAINING_OPTIMAL , AI::SWAMP::F16 , 72 * 2);
    coop::reduceSum(grads.Get().data , int(AI::SWAMP::down3OffsetBuffer.BIAS_GRAD_OFFSET) , dz);

    const AI::SWAMP::Cascade z2 = AI::SWAMP::SWAMPCascade[1];

    int2 p = id;
    int2 m = p / AI::SWAMP::POOL;
    float dh2[8];
    float dh5[8];
    layer3InputGradient( m ,dh2);
    layer4InputGradient(p , dh5);

    if(any(id >= uint2(z2.width , z2.height))) return;
    float count = 0.0f;

    [unroll]
    for(uint32_t i = 0 ; i < AI::SWAMP::POOL_AREA ; i++)
    {
        const int2 tap = m * int(AI::MUD::POOL) + int2(int(i % AI::MUD::POOL) , int(i / AI::MUD::POOL));
        if(all(tap < int2(int(z2.width) , int(z2.height)))) count += 1.0f;   
    }

    const float inversed = count > 0.0f ? 1.0f / count : 0.0f;
    const uint index = z2.offset + id.y * z2.width + id.x;
    AI::SWAMP::Weights w = AI::SWAMP::SWAMPTranslation[index];
    float z[8];
    w.getZ(z);

    float weights[8];

    [unroll]
    for(uint32_t i = 0 ; i < 8 ; i++)
    {
        const float sum = inversed * dh2[i] + dh5[i];
        const float gate = z[i] > 0.0f ? 1.0f : AI::SWAMP::LEAKY_SLOPE;
        weights[i] = isfinite(sum) ? clamp(sum * gate , -GRADIENT_LIMIT , GRADIENT_LIMIT) : 0.0f;
    }

    w.storeDZ(weights);
    AI::SWAMP::SWAMPTranslation[index] = w;
}


static const float SIGNAL_EPSILON = 1e-3f;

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

#include "../../include/AI/SWAMP/SWAMPHistory.hlsl"

// the teacher is ReBLUR : it writes into diffuseImage and into indirectImage ( the resolution of the indirect )
void readTeacher(const uint2 pixel , out float3 diffuse , out float3 indirect)
{
    diffuse = diffuseImage[pixel].xyz;
    indirect = upsampleIndirect(pixel , false);
}

float relativeLoss(const float3 result , const float3 ideal , out float3 g)
{
    const float3 denominator = result * result + SIGNAL_EPSILON;
    const float3 difference = result - ideal;
    g = 2.0f * difference / denominator / 3.0f;
    return min(dot(difference * difference / denominator , 1.0f / 3.0f) , 100.0f);
}

float alphaLogitGradient(const float netAlpha , const float count , const float3 accumulated , const float3 history , const float3 ideal)
{
    if(count <= 0.0f) return 0.0f;   // no history : alpha is 1 whatever the net says

    const float floorAlpha = 1.0f / (count + 1.0f);
    const float alpha = max(netAlpha , floorAlpha);

    float3 g;
    relativeLoss(accumulated , ideal , g);
    const float dAlpha = dot(g , (accumulated - history) / alpha);

    // under the floor the net has no effect : it is not pushed further down
    if(netAlpha < floorAlpha && dAlpha > 0.0f) return 0.0f;
    return dAlpha * netAlpha * (1.0f - netAlpha);   // the derivative of the sigmoid
}

// dz of the 16 outputs of one pixel , lossValue : 0 for the sky
void outputGradient(const uint2 pixel , out float dz[16] , out float lossValue)
{
    dz = (float[16])0;
    lossValue = 0.0f;
    if(any(pixel >= directSize())) return;
    if(pixelCheck[pixel] != COLOR_PIXEL) return;

    AI::SWAMP::OutputWeights center = AI::SWAMP::SWAMPOutput[AI::SWAMP::outputIndex(pixel)];
    const float4 featuresDiffuse = center.diffuseFeatures();
    const float4 featuresIndirect = center.indirectFeatures();
    const float2 netAlpha = center.alpha();

    // the results of temporalPass of this frame
    const float4 centerDiffuse = AI::SWAMP::accumDiffuse[pixel];
    const float4 centerIndirect = AI::SWAMP::accumIndirect[pixel];

    // 1. the spatial again , the same taps as the forward
    const float centerDepth = depthImage[pixel].x;
    const float3 centerNormal = normalImage[pixel].xyz;

    const float historyCount = min(centerDiffuse.a , centerIndirect.a);
    const float young = saturate((YOUNG_HISTORY - historyCount) / (YOUNG_HISTORY - 1.0f));
    // the younger the history , the nearer the radius is to the maximal one , whatever the hit distance says
    const float radius = lerp(spatialRadius(pixel , historyCount) , SPATIAL_MAX_RADIUS , young);
    const uint tapCount = young > 0.0f ? MOX_SWAMP_SPATIAL_TAPS : MOX_SWAMP_SPATIAL_OLD_TAPS;

    uint seed = initSeed(pixel , generalBuffer.frameIndex);
    float rotationSin , rotationCos;
    sincos(rand(seed) * 6.2831853f , rotationSin , rotationCos);

    float3 sumDiffuse = centerDiffuse.xyz;
    float weightDiffuse = 1.0f;
    float3 sumIndirect = centerIndirect.xyz;
    float weightIndirect = 1.0f;

    float tapDiffuseW[MOX_SWAMP_SPATIAL_TAPS];
    float tapIndirectW[MOX_SWAMP_SPATIAL_TAPS];
    float3 tapDiffuse[MOX_SWAMP_SPATIAL_TAPS];
    float3 tapIndirect[MOX_SWAMP_SPATIAL_TAPS];
    float4 tapDiffuseD[MOX_SWAMP_SPATIAL_TAPS];
    float4 tapIndirectD[MOX_SWAMP_SPATIAL_TAPS];

    const int2 size = int2(directSize());

    [unroll] for(uint i = 0 ; i < MOX_SWAMP_SPATIAL_TAPS ; i++)
    {
        tapDiffuseW[i] = 0.0f;
        tapIndirectW[i] = 0.0f;
        tapDiffuse[i] = 0.0f;
        tapIndirect[i] = 0.0f;
        tapDiffuseD[i] = 0.0f;
        tapIndirectD[i] = 0.0f;

        if(i >= tapCount) continue;
        const float2 disk = young > 0.0f ? PoissonDisk[i] : SPATIAL_OLD_DISK[min(i , MOX_SWAMP_SPATIAL_OLD_TAPS - 1u)];
        const float2 offset = float2(disk.x * rotationCos - disk.y * rotationSin , disk.x * rotationSin + disk.y * rotationCos) * radius;
        const int2 tap = int2(pixel) + int2(round(offset));

        if(any(tap < 0) || any(tap >= size) || all(tap == int2(pixel))) continue;
        if(pixelCheck[tap] != COLOR_PIXEL) continue;

        AI::SWAMP::OutputWeights tapWeights = AI::SWAMP::SWAMPOutput[AI::SWAMP::outputIndex(tap)];
        tapDiffuseD[i] = featuresDiffuse - tapWeights.diffuseFeatures();
        tapIndirectD[i] = featuresIndirect - tapWeights.indirectFeatures();

        const float depthW = exp(-abs(centerDepth - depthImage[tap].x) / max(centerDepth , 1e-4f) * DEPTH_SIGMA);
        const float normalW = pow(saturate(dot(centerNormal , normalImage[tap].xyz)) , NORMAL_POWER);

        tapDiffuseW[i] = depthW * normalW * exp(-dot(tapDiffuseD[i] , tapDiffuseD[i]));
        tapIndirectW[i] = depthW * normalW * exp(-dot(tapIndirectD[i] , tapIndirectD[i]));
        tapDiffuse[i] = AI::SWAMP::accumDiffuse[tap].xyz;
        tapIndirect[i] = AI::SWAMP::accumIndirect[tap].xyz;

        sumDiffuse += tapDiffuseW[i] * tapDiffuse[i];
        weightDiffuse += tapDiffuseW[i];
        sumIndirect += tapIndirectW[i] * tapIndirect[i];
        weightIndirect += tapIndirectW[i];
    }

    const float3 diffuse = sumDiffuse / weightDiffuse;
    const float3 indirect = sumIndirect / weightIndirect;

    float3 diffuseIdeal , indirectIdeal;
    readTeacher(pixel , diffuseIdeal , indirectIdeal);

    // 2. the features : d result / d w_k = ( c_k - result ) / sum w , d w_k / d f = -2 w_k ( f - f_k )
    //    only the features of the centre get the gradient , the features of the taps are constants here
    float3 gDiffuse , gIndirect;
    lossValue = relativeLoss(diffuse , diffuseIdeal , gDiffuse) + relativeLoss(indirect , indirectIdeal , gIndirect);

    float4 dDiffuseFeatures = 0.0f;
    float4 dIndirectFeatures = 0.0f;
    [unroll] for(uint i = 0 ; i < MOX_SWAMP_SPATIAL_TAPS ; i++)
    {
        dDiffuseFeatures += dot(gDiffuse , tapDiffuse[i] - diffuse) / weightDiffuse * (-2.0f * tapDiffuseW[i]) * tapDiffuseD[i];
        dIndirectFeatures += dot(gIndirect , tapIndirect[i] - indirect) / weightIndirect * (-2.0f * tapIndirectW[i]) * tapIndirectD[i];
    }

    // 3. the alphas
    float2 prevPosition;
    const bool hasHistory = reprojectPosition(pixel , prevPosition);

    float4 historyDiffuseValue , historyIndirectValue;
    readHistory(pixel , prevPosition , hasHistory , historyDiffuseValue , historyIndirectValue);
    const float3 historyDiffuse = historyDiffuseValue.xyz;
    const float3 historyIndirect = historyIndirectValue.xyz;
    const float countDiffuse = historyDiffuseValue.a;
    const float countIndirect = historyIndirectValue.a;

    [unroll] for(uint k = 0 ; k < 4 ; k++)
    {
        dz[k] = dDiffuseFeatures[k];
        dz[4 + k] = dIndirectFeatures[k];
    }
    dz[8] = alphaLogitGradient(netAlpha.x , countDiffuse , centerDiffuse.xyz , historyDiffuse , diffuseIdeal);
    dz[9] = alphaLogitGradient(netAlpha.y , countIndirect , centerIndirect.xyz , historyIndirect , indirectIdeal);
    // 10 - 15 : free , zero

    [unroll] for(uint k = 0 ; k < 16 ; k++) dz[k] = isfinite(dz[k]) ? clamp(dz[k] , -GRADIENT_LIMIT , GRADIENT_LIMIT) : 0.0f;
    if(!isfinite(lossValue)) lossValue = 0.0f;
}

// the input of the layer 6 : 3x3 of the slot 4 ( the same resolution ) , zeros outside
Coop72 layer6Input(const int2 r)
{
    const AI::SWAMP::Cascade c = AI::SWAMP::SWAMPCascade[4];
    Coop8 inputs[9];
    [unroll]
    for(uint i = 0 ; i < 9 ; i++)
    {
        float h[8] = (float[8])0;
        const int2 pixel = r + windowOffset(i);
        if(all(pixel >= int2(0 , 0)) && all(pixel < int2(int(c.width) , int(c.height)))) AI::SWAMP::accumulateSlot(4u , pixel , 1.0f , h);
        inputs[i] = floatsToCoop8(h);
    }
    return buildCoop72(inputs);
}

void process6(const uint2 id)
{
    AI::SWAMP::BufPtr weights = AI::SWAMP::BufPtr(AI::SWAMP::up3PtrBuffer.pWeightBuffer);
    AI::SWAMP::BufPtr grads = AI::SWAMP::BufPtr(AI::SWAMP::up3PtrBuffer.pGradBuffer);
    const int f16 = AI::NKPD::NP_F16;

    float dh[8] = (float[8])0;

    // the pixel r = id of the slot 4 is in the windows of 9 pixels p : the sum of their taps of W^T * dz6( p )
    [unroll]
    for(uint n = 0 ; n < 9 ; n++)
    {
        const int2 offset = windowOffset(n);
        const uint2 p = uint2(int2(id) + offset);   // a negative coordinate is a huge number : it is outside

        float d[16];
        float lossValue;
        outputGradient(p , d , lossValue);

        const Coop16 dz = coop::construct16(float16_t(d[0]) , float16_t(d[1]) , float16_t(d[2]) , float16_t(d[3]) , float16_t(d[4]) , float16_t(d[5]) , float16_t(d[6]) , float16_t(d[7]) ,
                                            float16_t(d[8]) , float16_t(d[9]) , float16_t(d[10]) , float16_t(d[11]) , float16_t(d[12]) , float16_t(d[13]) , float16_t(d[14]) , float16_t(d[15]));

        if(n == 4u)   // the centre : the pixel itself
        {
            const Coop72 x = layer6Input(int2(id));
            coop::outerProduct(grads.Get().data , 0 , dz , x , AI::SWAMP::LAYOUT_TRAINING_OPTIMAL , f16 , 72 * 2);
            coop::reduceSum(grads.Get().data , int(AI::SWAMP::up3OffsetBuffer.BIAS_GRAD_OFFSET) , dz);

            if(all(id < directSize()) && pixelCheck[min(id , directSize() - 1u)] == COLOR_PIXEL) InterlockedAdd(AI::SWAMP::SWAMPGeneral[0].validCount , 1u);   // Adam divides by it
            if(lossValue > 0.0f)
            {
                atomicAddFloat(AI::SWAMP::SWAMPGeneral[0].loss , 1u , 0u , lossValue);
                InterlockedAdd(AI::SWAMP::SWAMPGeneral[0].lossCount , 1u);
            }
        }

        const Coop72 dInput = coop::matMul<Coop72>(dz , f16 , weights.Get().data , int(AI::SWAMP::up3OffsetBuffer.TRAINING_W_OFFSET) , f16 , 72 , 16 , AI::SWAMP::LAYOUT_TRAINING_OPTIMAL , true , 72 * 2 , 0);

        const uint tap = uint((1 - offset.y) * 3 + (1 - offset.x));
        [unroll]
        for(uint k = 0 ; k < 8 ; k++) dh[k] += float(coop::extractDynamic(dInput , int(tap * 8u + k)));
    }

    if(any(id >= directSize())) return;

    // dz of the slot 4 = dh * gate( z ) , z stays
    const AI::SWAMP::Cascade c = AI::SWAMP::SWAMPCascade[4];
    const uint index = c.offset + id.y * c.width + id.x;
    AI::SWAMP::Weights w = AI::SWAMP::SWAMPTranslation[index];

    float z[8];
    w.getZ(z);
    float dzSlot[8];
    [unroll]
    for(uint i = 0 ; i < 8 ; i++)
    {
        const float gate = z[i] > 0.0f ? 1.0f : AI::SWAMP::LEAKY_SLOPE;
        dzSlot[i] = isfinite(dh[i]) ? clamp(dh[i] * gate , -GRADIENT_LIMIT , GRADIENT_LIMIT) : 0.0f;
    }
    w.storeDZ(dzSlot);
    AI::SWAMP::SWAMPTranslation[index] = w;
}


[shader("compute")]
[numthreads(8 , 8 , 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    switch(push.layer)
    {
        case 1 : 
        {
            process1(id.xy);
            break;
        }
        case 2:
        {
            process2(id.xy);
            break;
        }

        case 3:
        {
            process3(id.xy);
            break;
        }

        case 4:
        {
            process4(id.xy);
            break;
        }

        case 5:
        {
            process5(id.xy);
            break;
        }

        case 6 :
        {
            process6(id.xy);
            break;
        }
    }
}
