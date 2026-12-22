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


[[vk::push_constant]]
struct 
{
    uint32_t layer;
} push;

#include "../../include/AI/MUD/MUDNet.hlsl"

#define CACHE_SIZE 10
#define CACHE_COUNT (CACHE_SIZE * CACHE_SIZE)
#define BORDER_COUNT (CACHE_COUNT - 64)

groupshared float16_t cacheValues[CACHE_COUNT * 11];   // layer 0 : the 11 numbers of the pixel ( FEATURE_COUNT ) , the others : h of the 8 neurons
groupshared float4 cacheGeometry[CACHE_COUNT];         // layer 0 : the position and the depth , depth < 0 : the sky or outside of the screen
groupshared float3 cacheDiffuse[CACHE_COUNT];          // layer 0 : the raw signals , for the blur of a young history
groupshared float3 cacheIndirect[CACHE_COUNT];

static const float YOUNG_HISTORY = 4.0f;

int2 borderPixel(const uint k)
{
    if(k < 10u) return int2(int(k) , 0);
    if(k < 20u) return int2(int(k) - 10 , CACHE_SIZE - 1);
    if(k < 28u) return int2(0 , int(k) - 19);
    return int2(CACHE_SIZE - 1 , int(k) - 27);
}

// layer 0 : the signals of a pixel with its history ( ~28 reads of images )
AI::MUD::PixelSignals cachePixel(const uint entry , const int2 pixel)
{
    AI::MUD::PixelSignals s = (AI::MUD::PixelSignals)0;
    float f[11] = (float[11])0;
    float4 geometry = float4(0.0f , 0.0f , 0.0f , -1.0f);

    if(all(pixel >= int2(0 , 0)) && all(pixel < int2(directSize())))
    {
        const uint2 q = uint2(pixel);
        if(pixelCheck[q] == COLOR_PIXEL)
        {
            geometry = float4(positionImage[q].xyz , depthImage[q]);
            s = AI::MUD::readPixelSignals(q , geometry.xyz , normalImage[q].xyz);   // P is the one of the cache : the reprojection does not read it again
            AI::MUD::pixelFeatures(s , f);
        }
    }

    cacheGeometry[entry] = geometry;
    cacheDiffuse[entry] = s.diffuse;
    cacheIndirect[entry] = s.indirect;
    [unroll]
    for(uint k = 0 ; k < 11 ; k++) cacheValues[entry * 11u + k] = float16_t(f[k]);
    return s;
}

void cacheNeurons(const uint layer , const uint entry , const int2 pixel)
{
    float h[8];
    if(layer < 3u) AI::MUD::readDownscale(pixel , layer , h);
    else if(layer < 5u) AI::MUD::readUpscale(pixel , layer , h);
    else AI::MUD::readSlot(pixel , 4u , h);

    float16_t v[8];
    [unroll]
    for(uint k = 0 ; k < 8 ; k++) v[k] = float16_t(clampFiniteFloat(h[k]));

    if(layer == 3u || layer == 4u)   // the skip of the decoder
    {
        const AI::MUD::Cascade skipCas = AI::MUD::MUDCascade[4u - layer];
        if(all(pixel >= int2(0 , 0)) && all(pixel < int2(int(skipCas.width) , int(skipCas.height))))
        {
            float z[8];
            AI::MUD::unpackWeights(AI::MUD::MUDTranslation[skipCas.offset + uint(pixel.y) * skipCas.width + uint(pixel.x)] , z);
            [unroll]
            for(uint n = 0 ; n < 8 ; n++)
            {
                const float16_t s = float16_t(clampFiniteFloat(z[n]));
                v[n] += max(s , s * coop::LEAKY_SLOPE);
            }
        }
    }

    [unroll]
    for(uint i = 0 ; i < 8 ; i++) cacheValues[entry * 11u + i] = v[i];
}

// the same tests as AI::MUD::neighbourMask , from the cache
uint cachedNeighbourMask(const uint centre , const float3 cN)
{
    const float4 c = cacheGeometry[centre];
    const float planeTolerance = max(AI::MUD::PLANE_MIN , length(c.xyz - generalBuffer.playerPosition) * AI::MUD::PLANE_RELATIVE);

    uint mask = 0u;
    [unroll]
    for(uint i = 0 ; i < 9 ; i++)
    {
        if(i != 4u)
        {
            const float4 g = cacheGeometry[uint(int(centre) + (int(i / 3u) - 1) * CACHE_SIZE + int(i % 3u) - 1)];
            if(g.w < 0.0f) continue;
            if(abs(c.w - g.w) / c.w > AI::NKPD::NKPD_DEPTH_CUTOFF) continue;
            if(abs(dot(g.xyz - c.xyz , cN)) > planeTolerance) continue;
        }
        mask |= 1u << i;
    }
    return mask;
}

// the 9 x 8 numbers of the window , only the pixels of the mask
Coop72 cachedWindow(const uint centre , const uint mask)
{
    float16_t data[72];
    [unroll]
    for(uint i = 0 ; i < 9 ; i++)
    {
        const uint entry = uint(int(centre) + (int(i / 3u) - 1) * CACHE_SIZE + int(i % 3u) - 1);
        const bool use = (mask & (1u << i)) != 0u;
        [unroll]
        for(uint k = 0 ; k < 8 ; k++) data[i * 8 + k] = use ? cacheValues[entry * 11u + k] : float16_t(0.0f);
    }
    return coop::construct72(LAYER_ROW8(0) , LAYER_ROW8(8) , LAYER_ROW8(16) , LAYER_ROW8(24) , LAYER_ROW8(32) , LAYER_ROW8(40) , LAYER_ROW8(48) , LAYER_ROW8(56) , LAYER_ROW8(64));
}

void firstLayer(const uint2 id , const uint centre , const AI::MUD::PixelSignals own)
{
    const uint slot = AI::MUD::MUDCascade[0].offset + id.y * AI::MUD::MUDCascade[0].width + id.x;
    if(pixelCheck[id] != COLOR_PIXEL)
    {
        AI::MUD::momentsResult[id] = float4(0.0f , 0.0f , 0.0f , 0.0f);
        AI::MUD::MUDTranslation[slot] = (AI::MUD::Weights)0;
        return;
    }

    AI::MUD::momentsResult[id] = AI::MUD::nextMoments(own.diffuse , own.indirect , own.past);

    const uint validMask = cachedNeighbourMask(centre , normalImage[id].xyz);

#if !MOX_MUD_TRAINING_REQUIRED
    {
        // the last layer reads them , so it does not reproject anything itself
        float3 diffuse = own.diffuse;
        float3 indirect = own.indirect;

        // a young history ( a disocclusion , the edge of the screen ) : the raw signal of 1 sample is blurred over the neighbours of the same surface
        const float young = saturate(1.0f - own.past.count / YOUNG_HISTORY);
        [branch] if(young > 0.0f)
        {
            float3 blurDiffuse = 0.0f;
            float3 blurIndirect = 0.0f;
            float weightSum = 0.0f;
            [unroll]
            for(uint i = 0 ; i < 9 ; i++)
            {
                if((validMask & (1u << i)) == 0u) continue;
                const uint entry = uint(int(centre) + (int(i / 3u) - 1) * CACHE_SIZE + int(i % 3u) - 1);
                const float w = (i == 4u) ? 2.0f : 1.0f;
                blurDiffuse += w * cacheDiffuse[entry];
                blurIndirect += w * cacheIndirect[entry];
                weightSum += w;
            }
            diffuse = lerp(diffuse , blurDiffuse / weightSum , young);
            indirect = lerp(indirect , blurIndirect / weightSum , young);
        }

        float count;
        AI::MUD::accumulateFrom(own.past , diffuse , indirect , count);
        AI::MUD::accumDiffuse[id] = float4(diffuse , own.past.count);
        AI::MUD::accumIndirect[id] = float4(indirect , float(validMask));
    }
#endif

    float16_t data[112];
    [unroll]
    for(uint i = 0 ; i < 9 ; i++)
    {
        const uint entry = uint(int(centre) + (int(i / 3u) - 1) * CACHE_SIZE + int(i % 3u) - 1);
        const bool use = (validMask & (1u << i)) != 0u;
        [unroll]
        for(uint k = 0 ; k < 11 ; k++) data[i * 11 + k] = use ? cacheValues[entry * 11u + k] : float16_t(0.0f);
    }

    float c[13];
    AI::MUD::centreFeatures(id , own , c);
    [unroll]
    for(uint n = 0 ; n < 13 ; n++) data[99 + n] = float16_t(c[n]);

    const Coop112 inputVector = coop::construct112(LAYER_ROW(0) , LAYER_ROW(16) , LAYER_ROW(32) , LAYER_ROW(48) , LAYER_ROW(64) , LAYER_ROW(80) , LAYER_ROW(96));
    BufPtr input = BufPtr(AI::MUD::down1PtrBuffer.pWeightBuffer);
    const int f16 = AI::NKPD::NP_F16;
    const Coop8 output = coop::matMulAdd<Coop8>(inputVector , AI::NKPD::NP_F16 , input.Get().data , 0 , f16 , input.Get().data , int(AI::MUD::down1OffsetBuffer.BIAS_OFFSET) , f16 , 8 , 112 , AI::NKPD::NP_LAYOUT_INFERENCING_OPTIMAL , false, 2 * 80 , 0);
    AI::MUD::MUDTranslation[slot] = fillWeights(output);
}

#if !MOX_MUD_TRAINING_REQUIRED
// it writes directly to the images
void lastLayer(const uint2 id , const uint centre)
{
    if(pixelCheck[id] != COLOR_PIXEL)
    {
        AI::MUD::diffuseResult[id] = float4(0.0f , 0.0f , 0.0f , 0.0f);
        AI::MUD::indirectResult[id] = float4(0.0f , 0.0f , 0.0f , 0.0f);
        diffuseHistoryImage[id] = float4(0.0f , 0.0f , 0.0f , 0.0f);
        return;
    }

    const float pastCount = AI::MUD::accumDiffuse[id].a;
    const uint validMask = uint(AI::MUD::accumIndirect[id].a + 0.5f);

    const Coop72 inputVector = cachedWindow(centre , validMask);
    BufPtr input = BufPtr(AI::MUD::up3PtrBuffer.pWeightBuffer);
    const int f16 = AI::NKPD::NP_F16;
    const Coop32 output = coop::clampFinite(coop::matMulAdd<Coop32>(inputVector , AI::NKPD::NP_F16 , input.Get().data , 0 , f16 , input.Get().data , int(AI::MUD::up3OffsetBuffer.BIAS_OFFSET) , f16 , 32 , 72 , AI::NKPD::NP_LAYOUT_INFERENCING_OPTIMAL , false , 2 * 144 , 0));

    const uint kernelStep = AI::MUD::kernelStepFromCount(id , pastCount);
    const uint kernel = AI::MUD::kernelMask(id , kernelStep);

    float diffuseLogits[16];
    float indirectLogits[16];
    [unroll]
    for(uint l = 0 ; l < 16 ; l++)
    {
        diffuseLogits[l] = float(coop::extractDynamic(output , int(l)));
        indirectLogits[l] = float(coop::extractDynamic(output , int(16u + l)));
    }

    float diffuseWeights[16];
    float indirectWeights[16];
    maskedSoftmax16(diffuseLogits , kernel , diffuseWeights);
    maskedSoftmax16(indirectLogits , kernel , indirectWeights);

    float3 diffuse = float3(0.0f , 0.0f , 0.0f);
    float3 indirect = float3(0.0f , 0.0f , 0.0f);
    float diffuseSum = 0.0f;
    float indirectSum = 0.0f;
    [unroll]
    for(uint n = 0 ; n < 16 ; n++)
    {
        if((kernel & (1u << n)) == 0u) continue;
        const uint2 q = uint2(int2(id) + AI::MUD::kernelOffset(n , kernelStep));
        if(diffuseWeights[n] >= AI::MUD::KERNEL_SKIP_WEIGHT)
        {
            diffuse += diffuseWeights[n] * AI::MUD::accumDiffuse[q].xyz;
            diffuseSum += diffuseWeights[n];
        }
        if(indirectWeights[n] >= AI::MUD::KERNEL_SKIP_WEIGHT)
        {
            indirect += indirectWeights[n] * AI::MUD::accumIndirect[q].xyz;
            indirectSum += indirectWeights[n];
        }
    }
    diffuse /= max(diffuseSum , 1e-6f);
    indirect /= max(indirectSum , 1e-6f);

    const float count = min(pastCount + 1.0f , AI::MUD::MAX_HISTORY_FRAMES);   // no history : pastCount is 0
    AI::MUD::diffuseResult[id] = float4(diffuse , count);   // not diffuseImage : the neighbours of the other threads read it . the alpha is the count of the history
    diffuseHistoryImage[id] = float4(count , count , 0.0f , 0.0f);   // the same count for diffuse ( r ) and indirect ( g )
    AI::MUD::indirectResult[id] = float4(indirect , 0.0f);   // the history of the next frame
    indirectFullImage[id] = float4(indirect , 1.0f);
}
#endif

// the layers between them : 72 -> 8
void middleLayer(const uint layer , const uint2 id , const uint centre)
{
    uint64_t weights;
    int bias;
    if(layer == 1u)     {weights = AI::MUD::down2PtrBuffer.pWeightBuffer; bias = int(AI::MUD::down2OffsetBuffer.BIAS_OFFSET);}
    else if(layer == 2u){weights = AI::MUD::down3PtrBuffer.pWeightBuffer; bias = int(AI::MUD::down3OffsetBuffer.BIAS_OFFSET);}
    else if(layer == 3u){weights = AI::MUD::up1PtrBuffer.pWeightBuffer;   bias = int(AI::MUD::up1OffsetBuffer.BIAS_OFFSET);}
    else                {weights = AI::MUD::up2PtrBuffer.pWeightBuffer;   bias = int(AI::MUD::up2OffsetBuffer.BIAS_OFFSET);}

    const Coop72 input = cachedWindow(centre , 0x1FFu);
    BufPtr buffer = BufPtr(weights);
    const int f16 = AI::NKPD::NP_F16;
    const AI::MUD::Cascade cas = AI::MUD::MUDCascade[layer];
    const Coop8 output = coop::matMulAdd<Coop8>(input , AI::NKPD::NP_F16 , buffer.Get().data , 0 , f16 , buffer.Get().data , bias , f16 , 8 , 72 , AI::NKPD::NP_LAYOUT_INFERENCING_OPTIMAL , false, 2 * 144 , 0);
    AI::MUD::MUDTranslation[cas.offset + id.y * cas.width + id.x] = fillWeights(output);
}

[shader("compute")]
[numthreads(8 , 8 , 1)]
void main(uint3 id : SV_DispatchThreadID , uint3 group : SV_GroupID , uint3 local : SV_GroupThreadID , uint index : SV_GroupIndex)
{
    const uint layer = push.layer;
#if MOX_MUD_TRAINING_REQUIRED
    // TRAINING : the forward pass of the last layer , the loss and the gradient are in the training pass ( it needs the logits for the backward ) . here nothing is written :
    // diffuseResult is the RAW signal and diffuseHistoryImage is written by NKPD
    if(layer == 5u) return;
#endif

    const int2 origin = int2(group.xy) * 8 - 1;   // the pixel of the entry ( 0 , 0 )
    const uint centre = (local.y + 1u) * CACHE_SIZE + local.x + 1u;

    // phase 1 : the pixel of the thread , then one of the border ( 36 threads of 64 have it ) . nobody leaves before the barrier : the neighbours wait for these values
    AI::MUD::PixelSignals own = (AI::MUD::PixelSignals)0;
    [loop]
    for(uint turn = 0 ; turn < 2 ; turn++)
    {
        if(turn == 1u && index >= BORDER_COUNT) break;
        const int2 place = turn == 0u ? int2(local.xy) + 1 : borderPixel(index);
        const uint entry = uint(place.y) * CACHE_SIZE + uint(place.x);
        [branch]
        if(layer == 0u)
        {
            const AI::MUD::PixelSignals s = cachePixel(entry , origin + place);
            if(turn == 0u) own = s;
        }
        else cacheNeurons(layer , entry , origin + place);
    }

    GroupMemoryBarrierWithGroupSync();

    // phase 2
    const uint slot = layer < 5u ? layer : 0u;   // the last layer writes the images : the full resolution , the size of the slot 0
    if(any(id.xy >= uint2(AI::MUD::MUDCascade[slot].width , AI::MUD::MUDCascade[slot].height))) return;

    [branch]
    if(layer == 0u) firstLayer(id.xy , centre , own);
#if !MOX_MUD_TRAINING_REQUIRED
    else [branch] if(layer == 5u) lastLayer(id.xy , centre);
#endif
    else middleLayer(layer , id.xy , centre);
}
