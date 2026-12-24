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
// 2 + 8 **2 = 100 
groupshared AI::SWAMP::Weights weights[100];

AI::SWAMP::Weights readWeights(const uint2 pixel , AI::SWAMP::Cascade cas , bool valid)
{
    AI::SWAMP::Weights a = (AI::SWAMP::Weights)0;
    if(valid)
    {
        const int id = cas.width * pixel.y + pixel.x;
        a = AI::SWAMP::SWAMPTranslation[id + cas.offset];
    }
    return a;
}

void processLayer2(const uint2 pixel , const uint2 DTid , uint linearThread)
{

    const AI::SWAMP::Cascade cas = AI::SWAMP::SWAMPCascade[1];
    const uint2 size = uint2(cas.width , cas.height);

    const int2 origin = int2(pixel) - int2(DTid) - 1;   // the pixel of the cell ( 0 , 0 )

    for(uint32_t k = linearThread ; k  < 100 ; k += 64)
    {
        const int2 nOrigin = origin + int2(k % 10 , k / 10);
        float h[8];
        AI::SWAMP::readDownscale(nOrigin , 1u , h);

        AI::SWAMP::Weights a = (AI::SWAMP::Weights)0;
        a.storeZ(h);
        weights[k] = a;
    }

    GroupMemoryBarrierWithGroupSync();

    if(any(pixel >= size)) return;
    
    // now lets make a vector as an input

    AI::SWAMP::Weights window[9];

    const int2 threadOrigin = DTid + 1;   // + 1 : the border of the cache
    [unroll] for(int32_t y = -1 ; y <= 1; y++)
    [unroll] for(int32_t x = -1 ; x <= 1 ; x++)
    {
        const int2 cell = threadOrigin + int2(x , y);
        const int slot = cell.y * 10 + cell.x;                    // groupshared : 10 cells in a row
        window[(y + 1) * 3 + (x + 1)] = weights[slot];
    }

    float16_t data[72];
    [unroll]
    for(uint i = 0 ; i < 9 ; i++)
    {
        float z[8];
        window[i].getZ(z);
        [unroll]
        for(uint n = 0 ; n < 8 ; n++) data[i * 8 + n] = float16_t(z[n]);
    }

    #define SWAMP_H8(b) data[(b) + 0] , data[(b) + 1] , data[(b) + 2] , data[(b) + 3] , data[(b) + 4] , data[(b) + 5] , data[(b) + 6] , data[(b) + 7]
    const Coop72 inputVector = coop::construct72(SWAMP_H8(0) , SWAMP_H8(8) , SWAMP_H8(16) , SWAMP_H8(24) , SWAMP_H8(32) ,
                                                 SWAMP_H8(40) , SWAMP_H8(48) , SWAMP_H8(56) , SWAMP_H8(64));
    #undef SWAMP_H8

    AI::SWAMP::BufPtr bufWeights = AI::SWAMP::BufPtr(AI::SWAMP::down2PtrBuffer.pWeightBuffer);
    const AI::OffsetData offsets = AI::SWAMP::down2OffsetBuffer;
    const Coop8 outputResult = coop::matMulAdd<Coop8>(inputVector , AI::SWAMP::F16 , bufWeights.Get().data , offsets.INFERENCE_W_OFFSET , AI::SWAMP::F16 ,
                                                      bufWeights.Get().data , offsets.BIAS_OFFSET , AI::SWAMP::F16 ,
                                                      8 , 72 , AI::SWAMP::LAYOUT_INFERENCING_OPTIMAL , false , 72 * 2 , 0);

    const Coop8 safe = coop::clampFinite(outputResult);
    float z[8];
    [unroll]
    for(uint n = 0 ; n < 8 ; n++) z[n] = float(coop::extractDynamic(safe , int(n)));

    AI::SWAMP::Weights result = (AI::SWAMP::Weights)0;
    result.storeZ(z);
    AI::SWAMP::SWAMPTranslation[cas.offset + pixel.y * cas.width + pixel.x] = result;
}

void processLayer3(const uint2 pixel , const uint2 DTid , uint linearThread)
{

    const AI::SWAMP::Cascade cas = AI::SWAMP::SWAMPCascade[2];
    const uint2 size = uint2(cas.width , cas.height);

    const int2 origin = int2(pixel) - int2(DTid) - 1;   // the pixel of the cell ( 0 , 0 )

    for(uint32_t k = linearThread ; k  < 100 ; k += 64)
    {
        const int2 nOrigin = origin + int2(k % 10 , k / 10);
        float h[8];
        AI::SWAMP::readDownscale(nOrigin , 2u , h);

        AI::SWAMP::Weights a = (AI::SWAMP::Weights)0;
        a.storeZ(h);
        weights[k] = a;
    }

    GroupMemoryBarrierWithGroupSync();

    if(any(pixel >= size)) return;
    
    // now lets make a vector as an input

    AI::SWAMP::Weights window[9];

    const int2 threadOrigin = DTid + 1;   // + 1 : the border of the cache
    [unroll] for(int32_t y = -1 ; y <= 1; y++)
    [unroll] for(int32_t x = -1 ; x <= 1 ; x++)
    {
        const int2 cell = threadOrigin + int2(x , y);
        const int slot = cell.y * 10 + cell.x;                    // groupshared : 10 cells in a row
        window[(y + 1) * 3 + (x + 1)] = weights[slot];
    }

    float16_t data[72];
    [unroll]
    for(uint i = 0 ; i < 9 ; i++)
    {
        float z[8];
        window[i].getZ(z);
        [unroll]
        for(uint n = 0 ; n < 8 ; n++) data[i * 8 + n] = float16_t(z[n]);
    }

    #define SWAMP_H8(b) data[(b) + 0] , data[(b) + 1] , data[(b) + 2] , data[(b) + 3] , data[(b) + 4] , data[(b) + 5] , data[(b) + 6] , data[(b) + 7]
    const Coop72 inputVector = coop::construct72(SWAMP_H8(0) , SWAMP_H8(8) , SWAMP_H8(16) , SWAMP_H8(24) , SWAMP_H8(32) ,
                                                 SWAMP_H8(40) , SWAMP_H8(48) , SWAMP_H8(56) , SWAMP_H8(64));
    #undef SWAMP_H8

    AI::SWAMP::BufPtr bufWeights = AI::SWAMP::BufPtr(AI::SWAMP::down3PtrBuffer.pWeightBuffer);
    const AI::OffsetData offsets = AI::SWAMP::down3OffsetBuffer;
    const Coop8 outputResult = coop::matMulAdd<Coop8>(inputVector , AI::SWAMP::F16 , bufWeights.Get().data , offsets.INFERENCE_W_OFFSET , AI::SWAMP::F16 ,
                                                      bufWeights.Get().data , offsets.BIAS_OFFSET , AI::SWAMP::F16 ,
                                                      8 , 72 , AI::SWAMP::LAYOUT_INFERENCING_OPTIMAL , false , 72 * 2 , 0);

    const Coop8 safe = coop::clampFinite(outputResult);
    float z[8];
    [unroll]
    for(uint n = 0 ; n < 8 ; n++) z[n] = float(coop::extractDynamic(safe , int(n)));

    AI::SWAMP::Weights result = (AI::SWAMP::Weights)0;
    result.storeZ(z);
    AI::SWAMP::SWAMPTranslation[cas.offset + pixel.y * cas.width + pixel.x] = result;

}

void processLayer4(const uint2 pixel , const uint2 DTid , uint linearThread)
{

    const AI::SWAMP::Cascade cas = AI::SWAMP::SWAMPCascade[3];
    const uint2 size = uint2(cas.width , cas.height);

    const int2 origin = int2(pixel) - int2(DTid) - 1;   // the pixel of the cell ( 0 , 0 )

    for(uint32_t k = linearThread ; k  < 100 ; k += 64)
    {
        const int2 nOrigin = origin + int2(k % 10 , k / 10);
        float h[8];
        AI::SWAMP::readUpscale(nOrigin , 3 , h);
        if(all(nOrigin >= 0) && all(nOrigin < int2(size))) AI::SWAMP::accumulateSlot(1u , nOrigin , 1.0f , h);   // skip : the slot of down2 , the same level
        AI::SWAMP::Weights a = (AI::SWAMP::Weights)0;
        a.storeZ(h);
        weights[k] = a;
    }

    GroupMemoryBarrierWithGroupSync();

    if(any(pixel >= size)) return;
    
    // now lets make a vector as an input

    AI::SWAMP::Weights window[9];

    const int2 threadOrigin = DTid + 1;   // + 1 : the border of the cache
    [unroll] for(int32_t y = -1 ; y <= 1; y++)
    [unroll] for(int32_t x = -1 ; x <= 1 ; x++)
    {
        const int2 cell = threadOrigin + int2(x , y);
        const int slot = cell.y * 10 + cell.x;                    // groupshared : 10 cells in a row
        window[(y + 1) * 3 + (x + 1)] = weights[slot];
    }

    float16_t data[72];
    [unroll]
    for(uint i = 0 ; i < 9 ; i++)
    {
        float z[8];
        window[i].getZ(z);
        [unroll]
        for(uint n = 0 ; n < 8 ; n++) data[i * 8 + n] = float16_t(z[n]);
    }

    #define SWAMP_H8(b) data[(b) + 0] , data[(b) + 1] , data[(b) + 2] , data[(b) + 3] , data[(b) + 4] , data[(b) + 5] , data[(b) + 6] , data[(b) + 7]
    const Coop72 inputVector = coop::construct72(SWAMP_H8(0) , SWAMP_H8(8) , SWAMP_H8(16) , SWAMP_H8(24) , SWAMP_H8(32) ,
                                                 SWAMP_H8(40) , SWAMP_H8(48) , SWAMP_H8(56) , SWAMP_H8(64));
    #undef SWAMP_H8

    AI::SWAMP::BufPtr bufWeights = AI::SWAMP::BufPtr(AI::SWAMP::up1PtrBuffer.pWeightBuffer);
    const AI::OffsetData offsets = AI::SWAMP::up1OffsetBuffer;
    const Coop8 outputResult = coop::matMulAdd<Coop8>(inputVector , AI::SWAMP::F16 , bufWeights.Get().data , offsets.INFERENCE_W_OFFSET , AI::SWAMP::F16 ,
                                                      bufWeights.Get().data , offsets.BIAS_OFFSET , AI::SWAMP::F16 ,
                                                      8 , 72 , AI::SWAMP::LAYOUT_INFERENCING_OPTIMAL , false , 72 * 2 , 0);

    const Coop8 safe = coop::clampFinite(outputResult);
    float z[8];
    [unroll]
    for(uint n = 0 ; n < 8 ; n++) z[n] = float(coop::extractDynamic(safe , int(n)));

    AI::SWAMP::Weights result = (AI::SWAMP::Weights)0;
    result.storeZ(z);
    AI::SWAMP::SWAMPTranslation[cas.offset + pixel.y * cas.width + pixel.x] = result;

}

void processLayer5(const uint2 pixel , const uint2 DTid , uint linearThread)
{

    const AI::SWAMP::Cascade cas = AI::SWAMP::SWAMPCascade[4];
    const uint2 size = uint2(cas.width , cas.height);

    const int2 origin = int2(pixel) - int2(DTid) - 1;   // the pixel of the cell ( 0 , 0 )

    for(uint32_t k = linearThread ; k  < 100 ; k += 64)
    {
        const int2 nOrigin = origin + int2(k % 10 , k / 10);
        float h[8];
        AI::SWAMP::readUpscale(nOrigin , 4 , h);
        if(all(nOrigin >= 0) && all(nOrigin < int2(size))) AI::SWAMP::accumulateSlot(0u , nOrigin , 1.0f , h);   // skip : the slot of down1 , the same level
        AI::SWAMP::Weights a = (AI::SWAMP::Weights)0;
        a.storeZ(h);
        weights[k] = a;
    }

    GroupMemoryBarrierWithGroupSync();

    if(any(pixel >= size)) return;
    
    // now lets make a vector as an input

    AI::SWAMP::Weights window[9];

    const int2 threadOrigin = DTid + 1;   // + 1 : the border of the cache
    [unroll] for(int32_t y = -1 ; y <= 1; y++)
    [unroll] for(int32_t x = -1 ; x <= 1 ; x++)
    {
        const int2 cell = threadOrigin + int2(x , y);
        const int slot = cell.y * 10 + cell.x;                    // groupshared : 10 cells in a row
        window[(y + 1) * 3 + (x + 1)] = weights[slot];
    }

    float16_t data[72];
    [unroll]
    for(uint i = 0 ; i < 9 ; i++)
    {
        float z[8];
        window[i].getZ(z);
        [unroll]
        for(uint n = 0 ; n < 8 ; n++) data[i * 8 + n] = float16_t(z[n]);
    }

    #define SWAMP_H8(b) data[(b) + 0] , data[(b) + 1] , data[(b) + 2] , data[(b) + 3] , data[(b) + 4] , data[(b) + 5] , data[(b) + 6] , data[(b) + 7]
    const Coop72 inputVector = coop::construct72(SWAMP_H8(0) , SWAMP_H8(8) , SWAMP_H8(16) , SWAMP_H8(24) , SWAMP_H8(32) ,
                                                 SWAMP_H8(40) , SWAMP_H8(48) , SWAMP_H8(56) , SWAMP_H8(64));
    #undef SWAMP_H8

    AI::SWAMP::BufPtr bufWeights = AI::SWAMP::BufPtr(AI::SWAMP::up2PtrBuffer.pWeightBuffer);
    const AI::OffsetData offsets = AI::SWAMP::up2OffsetBuffer;
    const Coop8 outputResult = coop::matMulAdd<Coop8>(inputVector , AI::SWAMP::F16 , bufWeights.Get().data , offsets.INFERENCE_W_OFFSET , AI::SWAMP::F16 ,
                                                      bufWeights.Get().data , offsets.BIAS_OFFSET , AI::SWAMP::F16 ,
                                                      8 , 72 , AI::SWAMP::LAYOUT_INFERENCING_OPTIMAL , false , 72 * 2 , 0);

    const Coop8 safe = coop::clampFinite(outputResult);
    float z[8];
    [unroll]
    for(uint n = 0 ; n < 8 ; n++) z[n] = float(coop::extractDynamic(safe , int(n)));

    AI::SWAMP::Weights result = (AI::SWAMP::Weights)0;
    result.storeZ(z);
    AI::SWAMP::SWAMPTranslation[cas.offset + pixel.y * cas.width + pixel.x] = result;

}

AI::SWAMP::OutputWeights produceWeights(const int slot , bool inRange , const uint2 pixel)
{
    AI::SWAMP::OutputWeights result = (AI::SWAMP::OutputWeights)0;

    if(inRange)
    {
        // slot : the cell of the pixel in the cache ( 10 cells in a row ) . 9 cells x 8 neurons -> 72
        float16_t data[72];
        [unroll] for(int y = -1 ; y <= 1 ; y++)
        [unroll] for(int x = -1 ; x <= 1 ; x++)
        {
            float z[8];
            AI::SWAMP::Weights cell = weights[slot + y * 10 + x];
            cell.getZ(z);
            const uint i = uint((y + 1) * 3 + (x + 1));
            [unroll]
            for(uint n = 0 ; n < 8 ; n++) data[i * 8 + n] = float16_t(z[n]);
        }

        #define SWAMP_H8(b) data[(b) + 0] , data[(b) + 1] , data[(b) + 2] , data[(b) + 3] , data[(b) + 4] , data[(b) + 5] , data[(b) + 6] , data[(b) + 7]
        const Coop72 inputVector = coop::construct72(SWAMP_H8(0) , SWAMP_H8(8) , SWAMP_H8(16) , SWAMP_H8(24) , SWAMP_H8(32) ,
                                                     SWAMP_H8(40) , SWAMP_H8(48) , SWAMP_H8(56) , SWAMP_H8(64));
        #undef SWAMP_H8

        AI::SWAMP::BufPtr bufWeights = AI::SWAMP::BufPtr(AI::SWAMP::up3PtrBuffer.pWeightBuffer);
        const AI::OffsetData offsets = AI::SWAMP::up3OffsetBuffer;
        const Coop16 output = coop::clampFinite(coop::matMulAdd<Coop16>(inputVector , AI::SWAMP::F16 , bufWeights.Get().data , offsets.INFERENCE_W_OFFSET , AI::SWAMP::F16 ,
                                                                        bufWeights.Get().data , offsets.BIAS_OFFSET , AI::SWAMP::F16 ,
                                                                        16 , 72 , AI::SWAMP::LAYOUT_INFERENCING_OPTIMAL , false , 72 * 2 , 0));

        float o[16];
        [unroll]
        for(uint n = 0 ; n < 16 ; n++) o[n] = float(coop::extractDynamic(output , int(n)));

        // 0 - 3 : features diffuse , 4 - 7 : features indirect , 8 , 9 : alpha ( sigmoid -> 0 .. 1 ) , 10 - 15 : free
        const float2 alpha = 1.0f / (1.0f + exp(-float2(o[8] , o[9])));
        result.store(float4(o[0] , o[1] , o[2] , o[3]) , float4(o[4] , o[5] , o[6] , o[7]) , alpha , depthImage[pixel] , pixelCheck[pixel] , normalImage[pixel].xyz);
    }

    return result;
}

void processLayer6(const uint2 pixel , const uint2 threadPixel , uint linearThread)
{
    uint2 size = directSize();
    bool inWindow = (all(pixel < size));

    // up3 has the same resolution as up2 : the input is the slot 4 directly ( the slots are 0 .. 4 )
    const AI::SWAMP::Cascade cas = AI::SWAMP::SWAMPCascade[4];
    const int2 cascadeSize = int2(cas.width , cas.height);

    const int2 origin = int2(pixel) - int2(threadPixel) - 1;   // the pixel of the cell ( 0 , 0 )

    for(uint32_t k = linearThread ; k  < 100 ; k += 64)
    {
        const int2 nOrigin = origin + int2(k % 10 , k / 10);
        float h[8] = (float[8])0;   // outside of the image : zeros
        if(all(nOrigin >= 0) && all(nOrigin < cascadeSize)) AI::SWAMP::accumulateSlot(4u , nOrigin , 1.0f , h);   // leakyRelu is inside
        AI::SWAMP::Weights a = (AI::SWAMP::Weights)0;
        a.storeZ(h);
        weights[k] = a;
    }

    GroupMemoryBarrierWithGroupSync();

    if(!inWindow) return;

    const int centre = int((threadPixel.y + 1) * 10 + threadPixel.x + 1);
    AI::SWAMP::SWAMPOutput[AI::SWAMP::outputIndex(pixel)] = produceWeights(centre , inWindow, pixel);
}

[shader("compute")]
[numthreads(8 , 8 , 1)]
void main(uint3 id : SV_DispatchThreadID , uint3 DTid : SV_GroupThreadID , uint linearThread : SV_GroupIndex)
{
    switch(push.layer)
    {
        case 2:
        {
            processLayer2(id.xy , DTid.xy , linearThread);
            break;
        }
        case 3:
        {
            processLayer3(id.xy , DTid.xy , linearThread);
            break;
        }

        case 4:
        {
            processLayer4(id.xy , DTid.xy , linearThread);
            break;
        }

        case 5:
        {
            processLayer5(id.xy , DTid.xy , linearThread);
            break;
        }

        case 6:
        {
            processLayer6(id.xy , DTid.xy , linearThread);
            break;
        }
    }
}
