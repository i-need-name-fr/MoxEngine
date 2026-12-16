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
    // the raw indirect is in the pool of JDU
    #define MOX_JDU_INCLUDED 3
    #include "../../include/AI/JDU/JDU.hlsl"
#endif
#define MOX_MUD_INCLUDED 2
#include "../../include/AI/MUD/MUD.hlsl"
#include "../../include/AI/MUD/MUDNet.hlsl"

[[vk::push_constant]]
struct
{
    uint32_t layer;
} push;

static const float TEACHER_CONFIDENT_COUNT = 8.0f;   // the teacher ( NKPD ) has at least this count of the history in the pixel : its signal can be trusted
static const float TEACHER_UNSURE_WEIGHT = 0.25f;    // the weight of the sample when the teacher is NOT sure
static const float GRADIENT_LIMIT = 30000.0f;        // dz is stored as half

int2 windowOffset(const uint n)
{
    return int2(int(n % 3u) - 1 , int(n / 3u) - 1);
}

void lastLayer(const uint2 p , out Coop72 x , out uint mask , out Coop32 dz , out float lossValue)
{
    const uint2 size = directSize();
    const bool inside = all(p < size);
    const uint2 safe = min(p , size - 1u);

    mask = inside ? AI::MUD::neighbourMask(p) : 0u;

    float data[72] = (float[72])0;
    [unroll]
    for(uint i = 0 ; i < 9 ; i++)
    {
        if((mask & (1u << i)) == 0u) continue;
        float h[8];
        AI::MUD::readSlot(int2(p) + windowOffset(i) , 4u , h);
        [unroll]
        for(uint k = 0 ; k < 8 ; k++) data[i * 8 + k] = h[k];
    }
    x = coop::construct72(LAYER_ROW8(0) , LAYER_ROW8(8) , LAYER_ROW8(16) , LAYER_ROW8(24) , LAYER_ROW8(32) , LAYER_ROW8(40) , LAYER_ROW8(48) , LAYER_ROW8(56) , LAYER_ROW8(64));

    BufPtr weights = BufPtr(AI::MUD::up3PtrBuffer.pWeightBuffer);
    const int f16 = AI::NKPD::NP_F16;
    const Coop32 logits = coop::clampFinite(coop::matMulAdd<Coop32>(x , AI::NKPD::NP_F16 , weights.Get().data , 0 , f16 , weights.Get().data , int(AI::MUD::up3OffsetBuffer.BIAS_OFFSET) , f16 , 32 , 72 , AI::NKPD::NP_LAYOUT_INFERENCING_OPTIMAL , false , 2 * 144 , 0));

    const uint kernelStep = inside ? AI::MUD::kernelStep(p) : 1u;
    const uint kernel = inside ? AI::MUD::kernelMask(p , kernelStep) : 0u;

    float diffuseLogits[16];
    float indirectLogits[16];
    [unroll]
    for(uint l = 0 ; l < 16 ; l++)
    {
        diffuseLogits[l] = float(coop::extractDynamic(logits , int(l)));
        indirectLogits[l] = float(coop::extractDynamic(logits , int(16u + l)));
    }

    float diffuseWeights[16];
    float indirectWeights[16];
    maskedSoftmax16(diffuseLogits , kernel , diffuseWeights);
    maskedSoftmax16(indirectLogits , kernel , indirectWeights);

    float3 diffuseSignal[16];
    float3 indirectSignal[16];
    float3 diffuse = float3(0.0f , 0.0f , 0.0f);
    float3 indirect = float3(0.0f , 0.0f , 0.0f);
    [unroll]
    for(uint n = 0 ; n < 16 ; n++)
    {
        diffuseSignal[n] = float3(0.0f , 0.0f , 0.0f);
        indirectSignal[n] = float3(0.0f , 0.0f , 0.0f);
        if((kernel & (1u << n)) == 0u) continue;

        const uint2 q = uint2(int2(p) + AI::MUD::kernelOffset(n , kernelStep));
        AI::MUD::readAccumulatedSignals(q , diffuseSignal[n] , indirectSignal[n]);
        diffuse += diffuseWeights[n] * diffuseSignal[n];
        indirect += indirectWeights[n] * indirectSignal[n];
    }

    // the teacher : NKPD has made diffuseImage clean ( the raw signal is in diffuseResult ) , indirectImage is the full resolution teacher
    const float3 diffuseIdeal = diffuseImage[safe].xyz;
    const float3 indirectIdeal = indirectImage[safe].xyz;

    const float3 gDiffuse = 2.0f * (diffuse - diffuseIdeal) / (diffuse * diffuse + 1e-3f);
    const float3 gIndirect = 2.0f * (indirect - indirectIdeal) / (indirect * indirect + 1e-3f);
    const bool useStep = inside && mask != 0u && all(isfinite(gDiffuse)) && all(isfinite(gIndirect));

    const float2 teacherCount = diffuseHistoryImage[safe].xy;
    const float diffuseSample = teacherCount.x >= TEACHER_CONFIDENT_COUNT ? 1.0f : TEACHER_UNSURE_WEIGHT;
    const float indirectSample = teacherCount.y >= TEACHER_CONFIDENT_COUNT ? 1.0f : TEACHER_UNSURE_WEIGHT;

    dz = coop::splat32(float16_t(0.0f));
    [unroll]
    for(uint m = 0 ; m < 16 ; m++)
    {
        // the derivative of the softmax : dl_i = w_i * ( dot( g , c_i ) - dot( g , result ) ) , result = sum w_j c_j
        const float dDiffuse = diffuseWeights[m] * dot(gDiffuse , diffuseSignal[m] - diffuse) * diffuseSample;
        const float dIndirect = indirectWeights[m] * dot(gIndirect , indirectSignal[m] - indirect) * indirectSample;
        dz = coop::insertDynamic(dz , float16_t((useStep && isfinite(dDiffuse)) ? clamp(dDiffuse , -GRADIENT_LIMIT , GRADIENT_LIMIT) : 0.0f) , int(m));
        dz = coop::insertDynamic(dz , float16_t((useStep && isfinite(dIndirect)) ? clamp(dIndirect , -GRADIENT_LIMIT , GRADIENT_LIMIT) : 0.0f) , int(16u + m));
    }

    const float3 dDiffuseValue = diffuse - diffuseIdeal;
    const float3 dIndirectValue = indirect - indirectIdeal;
    lossValue = useStep ? min(dot(dDiffuseValue * dDiffuseValue / (diffuse * diffuse + 1e-3f) , float3(1.0f , 1.0f , 1.0f)) / 3.0f , 100.0f)
                        + min(dot(dIndirectValue * dIndirectValue / (indirect * indirect + 1e-3f) , float3(1.0f , 1.0f , 1.0f)) / 3.0f , 100.0f) : 0.0f;
}

// the gradient dz of the pixel of the slot ( the half of dz of the struct ) , zero outside of the slot
void readSlotGradient(const uint slot , const int2 pixel , out float dz[8])
{
    dz = (float[8])0;
    const AI::MUD::Cascade c = AI::MUD::MUDCascade[slot];
    if(any(pixel < int2(0 , 0)) || any(pixel >= int2(int(c.width) , int(c.height)))) return;
    AI::MUD::Weights w = AI::MUD::MUDTranslation[c.offset + uint(pixel.y) * c.width + uint(pixel.x)];
    w.getDZ(dz);
}


void process1(uint2 id)
{
    /*

    BufPtr weights = BufPtr(AI::MUD::up3PtrBuffer.pWeightBuffer);
    BufPtr grads = BufPtr(AI::MUD::up3PtrBuffer.pGradBuffer);
    const int f16 = AI::NKPD::NP_F16;

    float dh[8] = (float[8])0;

    [unroll]
    for(uint n = 0 ; n < 9 ; n++)
    {
        const int2 offset = windowOffset(n);
        const uint2 p = uint2(int2(id) + offset);   // a negative coordinate is a huge number : it is outside

        Coop72 x;
        uint mask;
        Coop32 dz;
        float lossValue;
        lastLayer(p , x , mask , dz , lossValue);

        if(n == 4u)   // the centre : the pixel itself
        {
            coop::outerProduct(grads.Get().data , 0 , dz , x , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , f16 , 72 * 2);
            coop::reduceSum(grads.Get().data , int(AI::MUD::up3OffsetBuffer.BIAS_GRAD_OFFSET) , dz);
            if(lossValue > 0.0f) atomicAddFloat(AI::MUD::MUDGeneral[0].loss , 1u , 0u , lossValue);
        }

        const Coop72 dInput = coop::matMul<Coop72>(dz , f16 , weights.Get().data , int(AI::MUD::up3OffsetBuffer.TRAINING_W_OFFSET) , f16 , 72 , 32 , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , true , 72 * 2 , 0);

        const uint tap = uint((1 - offset.y) * 3 + (1 - offset.x));
        if((mask & (1u << tap)) != 0u)
        {
            [unroll]
            for(uint k = 0 ; k < 8 ; k++) dh[k] += float(coop::extractDynamic(dInput , int(tap * 8u + k)));
        }
    }

    const uint2 size = directSize();
    if(any(id >= size) || pixelCheck[id] != COLOR_PIXEL) return;

    // dz5 = dh * gate( z5 ) , it goes to the half of dz of the same struct ( z stays )
    const AI::MUD::Cascade c = AI::MUD::MUDCascade[4];
    const uint index = c.offset + id.y * c.width + id.x;
    AI::MUD::Weights w = AI::MUD::MUDTranslation[index];

    float z[8];
    w.getZ(z);
    float dz5[8];
    [unroll]
    for(uint i = 0 ; i < 8 ; i++)
    {
        const float gate = z[i] > 0.0f ? 1.0f : AI::MUD::LEAKY_SLOPE;
        dz5[i] = isfinite(dh[i]) ? clamp(dh[i] * gate , -GRADIENT_LIMIT , GRADIENT_LIMIT) : 0.0f;
    }
    w.storeDZ(dz5);
    AI::MUD::MUDTranslation[index] = w;
    */


    BufPtr grads = BufPtr(AI::MUD::down1PtrBuffer.pGradBuffer);
    const int f16 = AI::NKPD::NP_F16;

    const bool inside = all(id < directSize());
    const bool sky = !inside || pixelCheck[min(id , directSize() - 1u)] != COLOR_PIXEL;

    Coop112 x = coop::splat112(float16_t(0.0f));
    uint validMask = 0u;
    if(!sky) AI::MUD::fillFirstLayerVector(id , x , validMask);

    float centre[8];
    readSlotGradient(0u , int2(id) , centre);
    if(sky) centre = (float[8])0;
    const Coop8 dz1 = floatsToCoop8(centre);

    coop::outerProduct(grads.Get().data , 0 , dz1 , x , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , f16 , 112 * 2);
    coop::reduceSum(grads.Get().data , int(AI::MUD::down1OffsetBuffer.BIAS_GRAD_OFFSET) , dz1);
}

Coop72 layer5Input(const int2 r)
{
    Coop8 inputs[9];
    [unroll]
    for(uint i = 0 ; i < 9 ; i++)
    {
        float h[8];
        const int2 pixel = r + windowOffset(i);
        AI::MUD::readUpscale(pixel , 4u , h);
        inputs[i] = floatsToCoop8(h);

        const AI::MUD::Cascade skipCas = AI::MUD::MUDCascade[0];
        if(all(pixel >= int2(0 , 0)) && all(pixel < int2(int(skipCas.width) , int(skipCas.height))))
        {
            const Coop8 skip = coop::leakyRelu(weightsToCoop8(AI::MUD::MUDTranslation[skipCas.offset + uint(pixel.y) * skipCas.width + uint(pixel.x)]));
            inputs[i] = coop::add(skip , inputs[i]);
        }
    }
    return buildCoop72(inputs);
}

void layer2InputGradient(const int2 m , out float dh[8])
{
    BufPtr weights = BufPtr(AI::MUD::down2PtrBuffer.pWeightBuffer);
    const int f16 = AI::NKPD::NP_F16;
    dh = (float[8])0;

    [unroll]
    for(uint n = 0 ; n < 9 ; n++)
    {
        const int2 offset = windowOffset(n);
        float dz[8];
        readSlotGradient(1u , m + offset , dz);

        const Coop72 dInput = coop::matMul<Coop72>(floatsToCoop8(dz) , f16 , weights.Get().data , int(AI::MUD::down2OffsetBuffer.TRAINING_W_OFFSET) , f16 , 72 , 8 , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , true , 72 * 2 , 0);
        const uint tap = uint((1 - offset.y) * 3 + (1 - offset.x));
        [unroll]
        for(uint k = 0 ; k < 8 ; k++) dh[k] += float(coop::extractDynamic(dInput , int(tap * 8u + k)));
    }
}

void layer3InputGradient(const int2 m , out float dh[8])
{
    BufPtr weights = BufPtr(AI::MUD::down3PtrBuffer.pWeightBuffer);
    const int f16 = AI::NKPD::NP_F16;
    dh = (float[8])0;

    [unroll]
    for(uint n = 0 ; n < 9 ; n++)
    {
        const int2 offset = windowOffset(n);
        float dz[8];
        readSlotGradient(2u , m + offset , dz);

        const Coop72 dInput = coop::matMul<Coop72>(floatsToCoop8(dz) , f16 , weights.Get().data , int(AI::MUD::down3OffsetBuffer.TRAINING_W_OFFSET) , f16 , 72 , 8 , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , true , 72 * 2 , 0);
        const uint tap = uint((1 - offset.y) * 3 + (1 - offset.x));
        [unroll]
        for(uint k = 0 ; k < 8 ; k++) dh[k] += float(coop::extractDynamic(dInput , int(tap * 8u + k)));
    }
}

Coop72 layer2Input(const int2 r)
{
    Coop8 inputs[9];
    [unroll]
    for(uint i = 0 ; i < 9 ; i++)
    {
        float h[8];
        const int2 pixel = r + windowOffset(i);
        AI::MUD::readDownscale(pixel , 1u , h);
        inputs[i] = floatsToCoop8(h);
    }
    return buildCoop72(inputs);
}


// dh of the INPUT of the layer 5 in the pixel r ( the 8 numbers ) : the sum over the 9 pixels p whose windows have r : the tap of W^T * dz5( p ) . dz5 is in the slot z5
void layer5InputGradient(const int2 r , out float dh[8])
{
    BufPtr weights = BufPtr(AI::MUD::up2PtrBuffer.pWeightBuffer);
    const int f16 = AI::NKPD::NP_F16;
    dh = (float[8])0;

    [unroll]
    for(uint n = 0 ; n < 9 ; n++)
    {
        const int2 offset = windowOffset(n);
        float dz[8];
        readSlotGradient(4u , r + offset , dz);

        const Coop72 dInput = coop::matMul<Coop72>(floatsToCoop8(dz) , f16 , weights.Get().data , int(AI::MUD::up2OffsetBuffer.TRAINING_W_OFFSET) , f16 , 72 , 8 , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , true , 72 * 2 , 0);
        const uint tap = uint((1 - offset.y) * 3 + (1 - offset.x));
        [unroll]
        for(uint k = 0 ; k < 8 ; k++) dh[k] += float(coop::extractDynamic(dInput , int(tap * 8u + k)));
    }
}

void process2(uint2 id)
{
    BufPtr grads = BufPtr(AI::MUD::down2PtrBuffer.pGradBuffer);
    const int f16 = AI::NKPD::NP_F16;

    // 1.
    float centre[8];
    readSlotGradient(1u , int2(id) , centre);
    const Coop8 dz2 = floatsToCoop8(centre);
    const Coop72 x = layer2Input(int2(id));
    coop::outerProduct(grads.Get().data , 0 , dz2 , x , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , f16 , 72 * 2);
    coop::reduceSum(grads.Get().data , int(AI::MUD::down2OffsetBuffer.BIAS_GRAD_OFFSET) , dz2);

    // 2.
    const AI::MUD::Cascade z1 = AI::MUD::MUDCascade[0];
    const int2 q = int2(id);
    const int2 m = q / int(AI::MUD::POOL);

    float dhPool[8];
    layer2InputGradient(m , dhPool);    // every thread of the wave goes through it ( the cooperative vector )
    float dhSkip[8];
    layer5InputGradient(q , dhSkip);

    if(any(id >= uint2(z1.width , z1.height))) return;

    // the average in the forward pass was over the pixels of the block that are inside of the slot ( readDownscale ) : the same number here
    float count = 0.0f;
    [unroll]
    for(uint i = 0 ; i < AI::MUD::POOL_AREA ; i++)
    {
        const int2 tap = m * int(AI::MUD::POOL) + int2(int(i % AI::MUD::POOL) , int(i / AI::MUD::POOL));
        if(all(tap < int2(int(z1.width) , int(z1.height)))) count += 1.0f;
    }
    const float inverse = count > 0.0f ? 1.0f / count : 0.0f;

    const uint index = z1.offset + id.y * z1.width + id.x;
    AI::MUD::Weights w = AI::MUD::MUDTranslation[index];
    float z[8];
    w.getZ(z);
    float dz1[8];
    [unroll]
    for(uint k = 0 ; k < 8 ; k++)
    {
        const float sum = dhPool[k] * inverse + dhSkip[k];
        const float gate = z[k] > 0.0f ? 1.0f : AI::MUD::LEAKY_SLOPE;
        dz1[k] = isfinite(sum) ? clamp(sum * gate , -GRADIENT_LIMIT , GRADIENT_LIMIT) : 0.0f;
    }
    w.storeDZ(dz1);
    AI::MUD::MUDTranslation[index] = w;
}

Coop72 layer3Input(const int2 r)
{
    Coop8 inputs[9];
    [unroll]
    for(uint i = 0 ; i < 9 ; i++)
    {
        float h[8];
        const int2 pixel = r + windowOffset(i);
        AI::MUD::readDownscale(pixel , 2u , h);
        inputs[i] = floatsToCoop8(h);
    }
    return buildCoop72(inputs);
}

Coop72 layer4Input(const int2 r)
{
    Coop8 inputs[9];
    [unroll]
    for(uint i = 0 ; i < 9 ; i++)
    {
        float h[8];
        const int2 pixel = r + windowOffset(i);
        AI::MUD::readUpscale(pixel , 3u , h);
        inputs[i] = floatsToCoop8(h);

        const AI::MUD::Cascade skipCas = AI::MUD::MUDCascade[1];
        if(all(pixel >= int2(0 , 0)) && all(pixel < int2(int(skipCas.width) , int(skipCas.height))))
        {
            const Coop8 skip = coop::leakyRelu(weightsToCoop8(AI::MUD::MUDTranslation[skipCas.offset + uint(pixel.y) * skipCas.width + uint(pixel.x)]));
            inputs[i] = coop::add(skip , inputs[i]);
        }
    }
    return buildCoop72(inputs);
}

// dh of the INPUT of the layer 5 in the pixel r ( the 8 numbers ) : the sum over the 9 pixels p whose windows have r : the tap of W^T * dz5( p ) . dz5 is in the slot z5
void layer4InputGradient(const int2 r , out float dh[8])
{
    BufPtr weights = BufPtr(AI::MUD::up1PtrBuffer.pWeightBuffer);
    const int f16 = AI::NKPD::NP_F16;
    dh = (float[8])0;

    [unroll]
    for(uint n = 0 ; n < 9 ; n++)
    {
        const int2 offset = windowOffset(n);
        float dz[8];
        readSlotGradient(3u , r + offset , dz);

        const Coop72 dInput = coop::matMul<Coop72>(floatsToCoop8(dz) , f16 , weights.Get().data , int(AI::MUD::up1OffsetBuffer.TRAINING_W_OFFSET) , f16 , 72 , 8 , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , true , 72 * 2 , 0);
        const uint tap = uint((1 - offset.y) * 3 + (1 - offset.x));
        [unroll]
        for(uint k = 0 ; k < 8 ; k++) dh[k] += float(coop::extractDynamic(dInput , int(tap * 8u + k)));
    }
}

void process3(const uint2 id)
{
    BufPtr grads = BufPtr(AI::MUD::down3PtrBuffer.pGradBuffer);
    const int f16 = AI::NKPD::NP_F16;

    // 1.
    float centre[8];
    readSlotGradient(2u , int2(id) , centre);
    const Coop8 dz3 = floatsToCoop8(centre);
    const Coop72 x = layer3Input(int2(id));
    coop::outerProduct(grads.Get().data , 0 , dz3 , x , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , f16 , 72 * 2);
    coop::reduceSum(grads.Get().data , int(AI::MUD::down3OffsetBuffer.BIAS_GRAD_OFFSET) , dz3);

    // 2.
    const AI::MUD::Cascade z2 = AI::MUD::MUDCascade[1];
    const int2 q = int2(id);
    const int2 m = q / int(AI::MUD::POOL);

    float dhPool[8];
    layer3InputGradient(m , dhPool);    // every thread of the wave goes through it ( the cooperative vector )
    float dhSkip[8];
    layer4InputGradient(q , dhSkip);

    if(any(id >= uint2(z2.width , z2.height))) return;

    // the average in the forward pass was over the pixels of the block that are inside of the slot ( readDownscale ) : the same number here
    float count = 0.0f;
    [unroll]
    for(uint i = 0 ; i < AI::MUD::POOL_AREA ; i++)
    {
        const int2 tap = m * int(AI::MUD::POOL) + int2(int(i % AI::MUD::POOL) , int(i / AI::MUD::POOL));
        if(all(tap < int2(int(z2.width) , int(z2.height)))) count += 1.0f;
    }
    const float inverse = count > 0.0f ? 1.0f / count : 0.0f;

    const uint index = z2.offset + id.y * z2.width + id.x;
    AI::MUD::Weights w = AI::MUD::MUDTranslation[index];
    float z[8];
    w.getZ(z);
    float dz2[8];
    [unroll]
    for(uint k = 0 ; k < 8 ; k++)
    {
        const float sum = dhPool[k] * inverse + dhSkip[k];
        const float gate = z[k] > 0.0f ? 1.0f : AI::MUD::LEAKY_SLOPE;
        dz2[k] = isfinite(sum) ? clamp(sum * gate , -GRADIENT_LIMIT , GRADIENT_LIMIT) : 0.0f;
    }
    w.storeDZ(dz2);
    AI::MUD::MUDTranslation[index] = w;
}

void process4(uint2 id)
{
    BufPtr grads = BufPtr(AI::MUD::up1PtrBuffer.pGradBuffer);
    const int f16 = AI::NKPD::NP_F16;

    // 1.
    float centre[8];
    readSlotGradient(3u , int2(id) , centre);
    const Coop8 dz5 = floatsToCoop8(centre);
    const Coop72 x = layer4Input(int2(id));
    coop::outerProduct(grads.Get().data , 0 , dz5 , x , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , f16 , 72 * 2);
    coop::reduceSum(grads.Get().data , int(AI::MUD::up1OffsetBuffer.BIAS_GRAD_OFFSET) , dz5);

    const AI::MUD::Cascade cur = AI::MUD::MUDCascade[3];   // z5 : the target of the upscale
    const AI::MUD::Cascade src = AI::MUD::MUDCascade[2];   // z4
    const uint2 groupBase = id & ~7u;
    if(any(groupBase >= uint2(src.width , src.height))) return;

    const int2 q = int2(id);
    const float2 ratio = float2(float(src.width) / float(cur.width) , float(src.height) / float(cur.height));
    // the pixels r that can have q in their bilinear taps : u( r ) = ( r + 0.5 ) * ratio - 0.5 is in ( q - 1 , q + 1 ) , 2 * POOL pixels on every axis
    const int2 start = int2(floor((float2(q) - 0.5f) / ratio - 0.5f)) + 1;

    float accumulated[8] = (float[8])0;
    [loop]
    for(int j = 0 ; j < int(AI::MUD::POOL) * 2 ; j++)
    {
        [loop]
        for(int i = 0 ; i < int(AI::MUD::POOL) * 2 ; i++)
        {
            const int2 r = start + int2(i , j);
            float weight = 0.0f;
            if(all(r >= int2(0 , 0)) && all(r < int2(int(cur.width) , int(cur.height))))
            {
                // exactly the taps of readUpscale ( the edge repeats : the tap is clamped , several taps of r can be the same pixel )
                const float2 gridPosition = (float2(r) + 0.5f) * ratio - 0.5f;
                const float2 base = floor(gridPosition);
                const float2 fraction = gridPosition - base;
                [unroll]
                for(uint t = 0 ; t < 4 ; t++)
                {
                    const int2 offset = int2(int(t & 1u) , int(t >> 1u));
                    const int2 tap = clamp(int2(base) + offset , int2(0 , 0) , int2(int(src.width) - 1 , int(src.height) - 1));
                    if(all(tap == q)) weight += (offset.x == 0 ? 1.0f - fraction.x : fraction.x) * (offset.y == 0 ? 1.0f - fraction.y : fraction.y);
                }
            }

            float dh[8];
            layer4InputGradient(r , dh);   // every thread of the wave goes through it ( the cooperative vector )
            [unroll]
            for(uint k = 0 ; k < 8 ; k++) accumulated[k] += weight * dh[k];
        }
    }

    if(any(id >= uint2(src.width , src.height))) return;

    const uint index = src.offset + id.y * src.width + id.x;
    AI::MUD::Weights w = AI::MUD::MUDTranslation[index];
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
    AI::MUD::MUDTranslation[index] = w;
}


// THE INPUT of the layer 5 ( up2 ) in the pixel r : the same 72 numbers as the forward pass ( the window 3 x 3 of up( act( z4 ) ) + act( z1 ) )


void process5(const uint2 id)
{
    BufPtr grads = BufPtr(AI::MUD::up2PtrBuffer.pGradBuffer);
    const int f16 = AI::NKPD::NP_F16;

    // 1.
    float centre[8];
    readSlotGradient(4u , int2(id) , centre);
    const Coop8 dz5 = floatsToCoop8(centre);
    const Coop72 x = layer5Input(int2(id));
    coop::outerProduct(grads.Get().data , 0 , dz5 , x , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , f16 , 72 * 2);
    coop::reduceSum(grads.Get().data , int(AI::MUD::up2OffsetBuffer.BIAS_GRAD_OFFSET) , dz5);

    // 2. the whole group is outside of the level 1 : nothing to do ( the condition is the same for the wave : the cooperative vector is safe )
    const AI::MUD::Cascade cur = AI::MUD::MUDCascade[4];   // z5 : the target of the upscale
    const AI::MUD::Cascade src = AI::MUD::MUDCascade[3];   // z4
    const uint2 groupBase = id & ~7u;
    if(any(groupBase >= uint2(src.width , src.height))) return;

    const int2 q = int2(id);
    const float2 ratio = float2(float(src.width) / float(cur.width) , float(src.height) / float(cur.height));
    // the pixels r that can have q in their bilinear taps : u( r ) = ( r + 0.5 ) * ratio - 0.5 is in ( q - 1 , q + 1 ) , 4 pixels on every axis
    const int2 start = int2(floor((float2(q) - 0.5f) / ratio - 0.5f)) + 1;

    float accumulated[8] = (float[8])0;
    [loop]
    for(int j = 0 ; j < int(AI::MUD::POOL) * 2 ; j++)
    {
        [loop]
        for(int i = 0 ; i < int(AI::MUD::POOL) * 2 ; i++)
        {
            const int2 r = start + int2(i , j);
            float weight = 0.0f;
            if(all(r >= int2(0 , 0)) && all(r < int2(int(cur.width) , int(cur.height))))
            {
                // exactly the taps of readUpscale ( the edge repeats : the tap is clamped , several taps of r can be the same pixel )
                const float2 gridPosition = (float2(r) + 0.5f) * ratio - 0.5f;
                const float2 base = floor(gridPosition);
                const float2 fraction = gridPosition - base;
                [unroll]
                for(uint t = 0 ; t < 4 ; t++)
                {
                    const int2 offset = int2(int(t & 1u) , int(t >> 1u));
                    const int2 tap = clamp(int2(base) + offset , int2(0 , 0) , int2(int(src.width) - 1 , int(src.height) - 1));
                    if(all(tap == q)) weight += (offset.x == 0 ? 1.0f - fraction.x : fraction.x) * (offset.y == 0 ? 1.0f - fraction.y : fraction.y);
                }
            }

            float dh[8];
            layer5InputGradient(r , dh);   // every thread of the wave goes through it ( the cooperative vector )
            [unroll]
            for(uint k = 0 ; k < 8 ; k++) accumulated[k] += weight * dh[k];
        }
    }

    if(any(id >= uint2(src.width , src.height))) return;

    const uint index = src.offset + id.y * src.width + id.x;
    AI::MUD::Weights w = AI::MUD::MUDTranslation[index];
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
    AI::MUD::MUDTranslation[index] = w;
}


void process6(const uint2 id)
{
    BufPtr weights = BufPtr(AI::MUD::up3PtrBuffer.pWeightBuffer);
    BufPtr grads = BufPtr(AI::MUD::up3PtrBuffer.pGradBuffer);
    const int f16 = AI::NKPD::NP_F16;

    float dh[8] = (float[8])0;

    [unroll]
    for(uint n = 0 ; n < 9 ; n++)
    {
        const int2 offset = windowOffset(n);
        const uint2 p = uint2(int2(id) + offset);   // a negative coordinate is a huge number : it is outside

        Coop72 x;
        uint mask;
        Coop32 dz;
        float lossValue;
        lastLayer(p , x , mask , dz , lossValue);

        if(n == 4u)   // the centre : the pixel itself
        {
            coop::outerProduct(grads.Get().data , 0 , dz , x , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , f16 , 72 * 2);
            coop::reduceSum(grads.Get().data , int(AI::MUD::up3OffsetBuffer.BIAS_GRAD_OFFSET) , dz);
            if(all(id < directSize()) && pixelCheck[id] == COLOR_PIXEL) InterlockedAdd(AI::MUD::MUDGeneral[0].validCount , 1u);   // Adam divides by it
            if(lossValue > 0.0f)
            {
                atomicAddFloat(AI::MUD::MUDGeneral[0].loss , 1u , 0u , lossValue);
                InterlockedAdd(AI::MUD::MUDGeneral[0].lossCount , 1u);
            }
        }

        const Coop72 dInput = coop::matMul<Coop72>(dz , f16 , weights.Get().data , int(AI::MUD::up3OffsetBuffer.TRAINING_W_OFFSET) , f16 , 72 , 32 , AI::NKPD::NP_LAYOUT_TRAINING_OPTIMAL , true , 72 * 2 , 0);

        const uint tap = uint((1 - offset.y) * 3 + (1 - offset.x));
        if((mask & (1u << tap)) != 0u)
        {
            [unroll]
            for(uint k = 0 ; k < 8 ; k++) dh[k] += float(coop::extractDynamic(dInput , int(tap * 8u + k)));
        }
    }

    const uint2 size = directSize();
    if(any(id >= size) || pixelCheck[id] != COLOR_PIXEL) return;

    // dz5 = dh * gate( z5 ) , it goes to the half of dz of the same struct ( z stays )
    const AI::MUD::Cascade c = AI::MUD::MUDCascade[4];
    const uint index = c.offset + id.y * c.width + id.x;
    AI::MUD::Weights w = AI::MUD::MUDTranslation[index];

    float z[8];
    w.getZ(z);
    float dz5[8];
    [unroll]
    for(uint i = 0 ; i < 8 ; i++)
    {
        const float gate = z[i] > 0.0f ? 1.0f : AI::MUD::LEAKY_SLOPE;
        dz5[i] = isfinite(dh[i]) ? clamp(dh[i] * gate , -GRADIENT_LIMIT , GRADIENT_LIMIT) : 0.0f;
    }
    w.storeDZ(dz5);
    AI::MUD::MUDTranslation[index] = w;
}


[shader("compute")]
[numthreads(8 , 8 , 1)]
void main(uint3 id :SV_DispatchThreadID)
{
    // the layers go from the last to the first : 5 ( up3 ) is the first one
    [branch] if(push.layer == 5u) process6(id.xy);
    else [branch] if(push.layer == 4u) process5(id.xy);
    else [branch] if(push.layer == 3u) process4(id.xy);
    else [branch] if(push.layer == 2u) process3(id.xy);
    else [branch] if(push.layer == 1u) process2(id.xy);
    else [branch] if(push.layer == 0u) process1(id.xy);
}