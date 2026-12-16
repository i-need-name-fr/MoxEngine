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

[shader("compute")]
[numthreads(8 , 8 , 1)]
void main(uint3 id :SV_DispatchThreadID)
{
    [branch]
    if(push.layer == 0) // if we are doing the first one 
    {

        if(any(id.xy >= directSize())) return;

        AI::MUD::writeMoments(id.xy);

        const uint32_t offset = AI::MUD::MUDCascade[0].offset;
        const uint32_t slot = offset + id.y * AI::MUD::MUDCascade[0].width + id.x;
        if(pixelCheck[id.xy] != COLOR_PIXEL)
        {
            AI::MUD::MUDTranslation[slot] = (AI::MUD::Weights)0;
            return;
        }

        Coop112 inputVector;
        uint validMask;
        AI::MUD::fillFirstLayerVector(id.xy , inputVector , validMask);
        BufPtr input = BufPtr(AI::MUD::down1PtrBuffer.pWeightBuffer);
        const int f16 = AI::NKPD::NP_F16;
        Coop8 output = coop::matMulAdd<Coop8>(inputVector , AI::NKPD::NP_F16 , input.Get().data , 0 , f16 , input.Get().data , int(AI::MUD::down1OffsetBuffer.BIAS_OFFSET) , f16 , 8 , 112 , AI::NKPD::NP_LAYOUT_INFERENCING_OPTIMAL , false, 2 * 80 , 0);
        AI::MUD::MUDTranslation[slot] = fillWeights(output);
        
    }
    else [branch] if(push.layer == 5) // if its the last one , since we are going to write directly to the images
    {
#if MOX_MUD_TRAINING_REQUIRED
        // TRAINING : the forward pass of the last layer , the loss and the gradient are in the training pass ( it needs the logits for the backward ) . here nothing is written :
        // diffuseResult is the RAW signal and diffuseHistoryImage is written by NKPD
        return;
#else

        if(any(id.xy >= directSize())) return;
        if(pixelCheck[id.xy] != COLOR_PIXEL)
        {
            AI::MUD::diffuseResult[id.xy] = float4(0.0f , 0.0f , 0.0f , 0.0f);
            AI::MUD::indirectResult[id.xy] = float4(0.0f , 0.0f , 0.0f , 0.0f);
            diffuseHistoryImage[id.xy] = float4(0.0f , 0.0f , 0.0f , 0.0f);
            return;
        }

        const uint validMask = AI::MUD::neighbourMask(id.xy);
        if(validMask == 0u)
        {
            float count;
            float3 accumulatedDiffuse , accumulatedIndirect;
            AI::MUD::accumulateSignals(id.xy , accumulatedDiffuse , accumulatedIndirect , count);
            AI::MUD::diffuseResult[id.xy] = float4(accumulatedDiffuse , count);
            diffuseHistoryImage[id.xy] = float4(count , count , 0.0f , 0.0f);   // the same count for diffuse ( r ) and indirect ( g )
            AI::MUD::indirectResult[id.xy] = float4(accumulatedIndirect , 0.0f);
            indirectFullImage[id.xy] = float4(accumulatedIndirect , 1.0f);   // the strong history : no net , the upsampled signal ( there is no history of indirect yet )
            return;
        }

        float data[72] = (float[72])0;
        [unroll]
        for(uint i = 0 ; i < 9 ; i++)
        {
            if((validMask & (1u << i)) == 0u) continue;
            float h[8];
            AI::MUD::readSlot(int2(id.xy) + int2(int(i % 3u) - 1 , int(i / 3u) - 1) , 4u , h);
            [unroll]
            for(uint k = 0 ; k < 8 ; k++) data[i * 8 + k] = h[k];
        }
        const Coop72 inputVector = coop::construct72(LAYER_ROW8(0) , LAYER_ROW8(8) , LAYER_ROW8(16) , LAYER_ROW8(24) , LAYER_ROW8(32) , LAYER_ROW8(40) , LAYER_ROW8(48) , LAYER_ROW8(56) , LAYER_ROW8(64));

        BufPtr input = BufPtr(AI::MUD::up3PtrBuffer.pWeightBuffer);
        const int f16 = AI::NKPD::NP_F16;
        const Coop32 output = coop::clampFinite(coop::matMulAdd<Coop32>(inputVector , AI::NKPD::NP_F16 , input.Get().data , 0 , f16 , input.Get().data , int(AI::MUD::up3OffsetBuffer.BIAS_OFFSET) , f16 , 32 , 72 , AI::NKPD::NP_LAYOUT_INFERENCING_OPTIMAL , false , 2 * 144 , 0));

        const AI::MUD::History pastHistory = AI::MUD::reprojectHistory(id.xy);   // the only reprojection of the pixel itself : the step and the count come from it
        const uint kernelStep = AI::MUD::kernelStepFromCount(id.xy , pastHistory.count);
        const uint kernel = AI::MUD::kernelMask(id.xy , kernelStep);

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
            const bool useDiffuse = diffuseWeights[n] >= AI::MUD::KERNEL_SKIP_WEIGHT;
            const bool useIndirect = indirectWeights[n] >= AI::MUD::KERNEL_SKIP_WEIGHT;
            if(!useDiffuse && !useIndirect) continue;   // the history of this point is not read at all
            const uint2 q = uint2(int2(id.xy) + AI::MUD::kernelOffset(n , kernelStep));
            float3 neighbourDiffuse , neighbourIndirect;
            AI::MUD::readAccumulatedSignals(q , neighbourDiffuse , neighbourIndirect);
            if(useDiffuse)
            {
                diffuse += diffuseWeights[n] * neighbourDiffuse;
                diffuseSum += diffuseWeights[n];
            }
            if(useIndirect)
            {
                indirect += indirectWeights[n] * neighbourIndirect;
                indirectSum += indirectWeights[n];
            }
        }
        diffuse /= max(diffuseSum , 1e-6f);
        indirect /= max(indirectSum , 1e-6f);

        const float count = AI::MUD::nextCountFromHistory(pastHistory);
        AI::MUD::diffuseResult[id.xy] = float4(diffuse , count);   // not diffuseImage : the neighbours of the other threads read it . the alpha is the count of the history
        diffuseHistoryImage[id.xy] = float4(count , count , 0.0f , 0.0f);   // the same count for diffuse ( r ) and indirect ( g )
        AI::MUD::indirectResult[id.xy] = float4(indirect , 0.0f);   // the history of the next frame
        indirectFullImage[id.xy] = float4(indirect , 1.0f);
    #endif
    }
    else [branch] if(push.layer < 3) // for reading down scale format
    {

        const AI::MUD::Cascade cas = AI::MUD::MUDCascade[push.layer];
        const uint2 size = uint2(cas.width  , cas.height);
        if(any(id.xy >= size)) return;

        Coop8 inputs[9];
        for(uint i = 0 ; i < 9 ; i++)
        {
            float h[8];
            AI::MUD::readDownscale(int2(id.xy) + int2(int(i % 3u) - 1 , int(i / 3u) - 1) , push.layer , h);
            inputs[i] = floatsToCoop8(h);
        }

        Coop72 input = buildCoop72(inputs);
        BufPtr buffer = BufPtr(push.layer == 1 ? AI::MUD::down2PtrBuffer.pWeightBuffer : AI::MUD::down3PtrBuffer.pWeightBuffer);
        const int f16 = AI::NKPD::NP_F16;
        const uint32_t offset = AI::MUD::MUDCascade[push.layer].offset;
        const uint32_t slot = offset + id.y * AI::MUD::MUDCascade[push.layer].width + id.x;
        Coop8 output = coop::matMulAdd<Coop8>(input , AI::NKPD::NP_F16 , buffer.Get().data , 0 , f16 , buffer.Get().data , int(push.layer == 1 ? AI::MUD::down2OffsetBuffer.BIAS_OFFSET : AI::MUD::down3OffsetBuffer.BIAS_OFFSET) , f16 , 8 , 72 , AI::NKPD::NP_LAYOUT_INFERENCING_OPTIMAL , false, 2 * 144 , 0);
        AI::MUD::MUDTranslation[slot] = fillWeights(output);
    }
    else // for reading upscale format
    {

        const AI::MUD::Cascade cas = AI::MUD::MUDCascade[push.layer];
        const uint2 size = uint2(cas.width  , cas.height);
        if(any(id.xy >= size)) return;

        Coop8 inputs[9];
        for(uint i = 0 ; i < 9 ; i++)
        {
            float h[8];
            int2 pixel = int2(id.xy) + int2(int(i % 3u) - 1 , int(i / 3u) - 1);
            AI::MUD::readUpscale(pixel, push.layer , h);
            inputs[i] = floatsToCoop8(h);
            const AI::MUD::Cascade skipCas = AI::MUD::MUDCascade[4u - push.layer];
            if(all(pixel >= int2(0 , 0)) && all(pixel < int2(int(skipCas.width) , int(skipCas.height))))
            {
                const Coop8 skip = coop::leakyRelu(weightsToCoop8(AI::MUD::MUDTranslation[skipCas.offset + uint(pixel.y) * skipCas.width + uint(pixel.x)]));
                inputs[i] = coop::add(skip , inputs[i]);
            }
        }

        Coop72 input = buildCoop72(inputs);
        BufPtr buffer = BufPtr(push.layer == 3 ? AI::MUD::up1PtrBuffer.pWeightBuffer : AI::MUD::up2PtrBuffer.pWeightBuffer);
        const int f16 = AI::NKPD::NP_F16;
        const uint32_t offset = AI::MUD::MUDCascade[push.layer].offset;
        const uint32_t slot = offset + id.y * AI::MUD::MUDCascade[push.layer].width + id.x;
        Coop8 output = coop::matMulAdd<Coop8>(input , AI::NKPD::NP_F16 , buffer.Get().data , 0 , f16 , buffer.Get().data , int(push.layer == 3 ? AI::MUD::up1OffsetBuffer.BIAS_OFFSET : AI::MUD::up2OffsetBuffer.BIAS_OFFSET) , f16 , 8 , 72 , AI::NKPD::NP_LAYOUT_INFERENCING_OPTIMAL , false, 2 * 144 , 0);
        AI::MUD::MUDTranslation[slot] = fillWeights(output);
    }
}