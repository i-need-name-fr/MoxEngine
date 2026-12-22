#pragma once

#include "../NeuralBuffer/NeuralBuffer.hpp"
#include "../../moxSourceCluster/MDLAutoCluster.hpp"
#include "../../moxSourceCluster/IndirectExtent.hpp"
#include "../../SourceRegister/SourceRegister.hpp"

namespace mox
{
namespace Source
{
namespace AI
{

    class SWAMP final : public MDL::MDLAutoCluster
    {
    public: 

        enum class TranslationType
        {
            ToRowMajor,
            ToOptimal
        };

        inline static const std::string Name = "SWAMP";

        /*

        probably the amount of weights required for input

        amount for output
        it should be 3 weights ( признаки ) for each neighbour pixel , lets say the window will be 3x3 for 1 in each direction
        3 * 8 weights = 24 * 2 , since we want diffuse and indirect at the same time
        48 + 8
        other 8 are , weight for the center
        weight for alpha blending for both diffuse , indirect

        so 
        0-24 : diffuse weights ( признаки )
        24-48 : indirect weights ( признаки )
        48-54 : diffuse-indirect alpha weight , diffuse-indirect weight for center

        /\
        ||
        LEGACY

        OUTPUT REAL:

        ||  EACH PIXEL WILL HAVE 4 ПРИЗНАКОВ 
        ||  SPATIAL ACCUMULATION WILL BE USING THESE WEIGHTS AS AN INPUT
        ||  exp(-|f_center − f_neighbour|²)
        ||  


        input is 24
        0-3 : diffuse
        3-6 : indirect

        1 for variance diffuse
        2 for variance indirect

        1 for difference variance between temporal and candidate variance : diffuse
        2 for difference variance between temporal and candidate variance : indirect

        --------- 10 ---------

        TEMPORAL ACCUMULATED WEIGHTS

        1 for history length : diffuse 
        2 for history length : indirect 

        1 for difference with temporal accumulated history : diffuse 
        2 for difference with temporal accumulated history : indirect

        formula will be : (lum(a) - lum(b)) / (lum(a) + (lum(b))) or (lum(a) - lum(b)) / lum(a) + epsilon

        --------- 14 ---------

        ПРИЗНАКИ ПИКСЕЛЯ

        1 depth
        2 normal : 3
        4 albedo : 3 
        5 distance to player
        8 validness of UV
        9 motion length


        --------- 24 ---------

        2 free

        */
        

        inline static constexpr float LEARNING_RATE = 1e-4f;

        inline static constexpr uint32_t window = 3ul;

        inline static constexpr uint32_t inputCount = 24ul;   // the features of one pixel ( the list above )

        inline static constexpr uint32_t levelCount = MOX_SWAMP_LEVEL_COUNT;

        inline static constexpr uint32_t poolFactor = 4ul;

        inline static constexpr uint32_t slotCount = levelCount * 2ul - 1ul;

        // down1 is 1 x 1 : every pixel alone , the next layers look at the 3 x 3 of the 8 neurons
        Buffer::pNeuralBuffer<8 , inputCount , "SWAMP_downScale_1"> downScale1;
        Buffer::pNeuralBuffer<8 , window * window * 8 , "SWAMP_downScale_2"> downScale2;
        Buffer::pNeuralBuffer<8 , window * window * 8 , "SWAMP_downScale_3"> downScale3;

        Buffer::pNeuralBuffer<8 , window * window * 8 , "SWAMP_upScale_1"> upScale1;
        Buffer::pNeuralBuffer<8 , window * window * 8 , "SWAMP_upScale_2"> upScale2;
        Buffer::pNeuralBuffer<16 , window * window * 8 , "SWAMP_upScale_3"> upScale3;   // 4 features diffuse + 4 features indirect + 2 alpha , the other 6 are free

        Buffer::pDeviceReadableBuffer generalBuffer{};      // ::AI::SWAMP::GeneralInfo , readable : the loss goes to the log
        Buffer::pDeviceStaticBuffer translationBuffer{};    // ::AI::SWAMP::Weights : z of all the slots , between the layers
        Buffer::pDeviceStaticBuffer cascadeBuffer{};        // ::AI::SWAMP::Cascade [slotCount]

        Buffer::pDeviceStaticBuffer resultedOutput{};       // ::AI::SWAMP::OutputWeights per full resolution pixel

        std::array<Image::pFrameTarget, 2> accumulatedDiffuse{}; // for temporal accumulation WITHOUT SPATIAL
        std::array<Image::pFrameTarget, 2> accumulatedIndirect{}; // same for indirect
        // history is in the alpha channel

        std::array<Image::pFrameTarget , 2> indirectVariancePool{}; // for dispertion , rg32f : mean and mean^2 of the luminance
        std::array<Image::pFrameTarget , 2> diffuseVariancePool{}; // for dispertion , rg32f

        std::array<Image::pFrameTarget , 2> diffuseResult{}; // output of AI
        std::array<Image::pFrameTarget , 2> indirectResult{}; // same but for indirect

        using TranslateType = std::function<void(VkCommandBuffer& , const TranslationType)>;
        using ProcessAdam = std::function<void(VkCommandBuffer&)>;
        using RequestAnnulment = std::function<void(VkCommandBuffer&)>;
        using RequestLayerBarrier = std::function<void(VkCommandBuffer&)>;
        using RequestPassBarrier = std::function<void(VkCommandBuffer&)>;

        inline static const std::string TranslateTypeName = "__MVE_SWAMP_FUNCTION_TRANSLATION";
        inline static const std::string ProcessAdamName = "__MVE_SWAMP_FUNCTION_ADAM";
        inline static const std::string RequestAnnulmentName = "__MVE_SWAMP_FUNCTION_ANNULMENT";
        inline static const std::string RequestLayerBarrierName = "__MVE_SWAMP_FUNCTION_LAYER_BARRIER";
        inline static const std::string RequestPassBarrierName = "__MVE_SWAMP_FUNCTION_PASS_BARRIER";

        void logLoss() noexcept
        {
            const auto data = generalBuffer->getBuffetDataSingular<::AI::SWAMP::GeneralInfo>();
            if(data.lossStep == 0 || data.lossStep == lastLossStep) return;
            lastLossStep = data.lossStep;

            engineLogger(std::format("[ SWAMP ] step {:>7} | loss {:.5f}" , data.lossStep , data.lossReport));
        }

        // the first frame : all the histories are zero ( call it once , like MUD::cleanImages )
        void cleanImages(VkCommandBuffer& cmd) noexcept
        {
            if(imagesCleared || !cmd) return;
            imagesCleared = true;

            const std::array<Image::FrameTarget* , 12> images = {accumulatedDiffuse[0].get() , accumulatedDiffuse[1].get() , accumulatedIndirect[0].get() , accumulatedIndirect[1].get() ,
                                                                 diffuseVariancePool[0].get() , diffuseVariancePool[1].get() , indirectVariancePool[0].get() , indirectVariancePool[1].get() ,
                                                                 diffuseResult[0].get() , diffuseResult[1].get() , indirectResult[0].get() , indirectResult[1].get()};

            const auto transition = [&](const bool fromUndefined , const VkAccessFlags2 access , const VkPipelineStageFlags2 stage) -> void
            {
                std::array<VkImageMemoryBarrier2 , images.size()> barriers{};
                uint32_t count = 0;
                for(Image::FrameTarget* image : images)
                {
                    if(!image) continue;
                    barriers[count] = fromUndefined ? image->translateUndefined(access , stage) : image->translate(access , stage);
                    count++;
                }

                if(count == 0) return;

                VkDependencyInfo info{};
                info.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                info.imageMemoryBarrierCount = count;
                info.pImageMemoryBarriers = barriers.data();
                vkCmdPipelineBarrier2(cmd , &info);
            };

            transition(true , VK_ACCESS_2_TRANSFER_WRITE_BIT , VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT);

            for(Image::FrameTarget* image : images)
            {
                if(image) image->clean(cmd);
            }

            transition(false , VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT , VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        }

        // the size of the level : ceil of the division by poolFactor every time
        MOX_NO_DISCARD static VkExtent2D levelExtent(const VkExtent2D base , const uint32_t level) noexcept
        {
            VkExtent2D extent = base;
            for(uint32_t i = 0; i < level; i++)
            {
                extent.width = std::max(1u , (extent.width + poolFactor - 1u) / poolFactor);
                extent.height = std::max(1u , (extent.height + poolFactor - 1u) / poolFactor);
            }
            return extent;
        }

        // the level of the slot : down 1 , 2 , 3 -> 0 , 1 , 2 and up 1 , 2 -> 1 , 0
        MOX_NO_DISCARD static constexpr uint32_t  slotLevel(const uint32_t slot) noexcept
        {
            return slot < levelCount ? slot : (levelCount * 2ul - 2ul - slot);
        }

        explicit SWAMP(moxContext2* context) : MDL::MDLAutoCluster(context , "SWAMP")
        {
            const auto result = _implInit();
            if(!result.has_value())
            {
                processDelete();
                engineLogger(result);
                THROW_MESSAGE;
            }
        }

        ~SWAMP() noexcept
        {
            processDelete();
        }

    private:

        bool imagesCleared{false};
        std::uint32_t lossFrames{0};
        std::uint32_t lastLossStep{0};

        void processDelete() noexcept override
        {
            downScale1 = nullptr;
            downScale2 = nullptr;
            downScale3 = nullptr;

            upScale1 = nullptr;
            upScale2 = nullptr;
            upScale3 = nullptr;

            generalBuffer = nullptr;
            translationBuffer = nullptr;
            cascadeBuffer = nullptr;
            resultedOutput = nullptr;

            for(uint32_t i = 0; i < 2; i++)
            {
                accumulatedDiffuse[i] = nullptr;
                accumulatedIndirect[i] = nullptr;
                diffuseVariancePool[i] = nullptr;
                indirectVariancePool[i] = nullptr;
                diffuseResult[i] = nullptr;
                indirectResult[i] = nullptr;
            }

            SourceCluster::processDelete();
        }

        // the 7 sources of one layer : <prefix><the name of the buffer> , the same as MUD
        template<typename Layer>
        MOX_NO_DISCARD ErrorDataOutput<void> _implAddLayerSources(Layer& layer , const std::string& prefix) noexcept
        {
            {
                const auto result = _implAddSource(layer->infoBuffer.get() , prefix + "OffsetBuffer");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(layer->ptrBuffer.get() , prefix + "PtrBuffer");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(layer->gradsBuffer.get() , prefix + "GradBuffer");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(layer->stagingGradBuffer.get() , prefix + "StagingGradBuffer");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(layer->weightBuffer.get() , prefix + "WeightBuffer");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(layer->stagingWeightBuffer.get() , prefix + "StagingWeightBuffer");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(layer->paramBuffer.get() , prefix + "ParamBuffer");
                MOX_CHECK_RESULT(result)
            }

            return {};
        }

        template<typename Layer>
        MOX_NO_DISCARD std::shared_ptr<Layer> _implMakeLayer() noexcept(false)
        {
            typename Layer::CreateInfo info{};
            info.context = context;
            info.needsToWriteFile = true;
            info.learningRate = LEARNING_RATE;
            return std::make_shared<Layer>(info);
        }

        MOX_NO_DISCARD static Image::FrameTarget::CreateInfo _implImageInfo(moxContext2* context , const VkExtent2D extent , const VkFormat format) noexcept
        {
            Image::FrameTarget::CreateInfo info{};
            info.context = context;
            info.imageFormat = format;
            info.imageUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            info.imageType = VK_IMAGE_TYPE_2D;
            info.viewType = VK_IMAGE_VIEW_TYPE_2D;
            info.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
            info.extent = extent;
            info.clear = VkClearColorValue{};   // zero : float and uint
            info.layerCount = 1;
            info.mipMapCount = 1;
            return info;
        }

        MOX_NO_DISCARD ErrorDataOutput<void> _implInit() noexcept
        {
            try
            {
                downScale1 = _implMakeLayer<Buffer::NeuralBuffer<8 , inputCount , "SWAMP_downScale_1">>();
                downScale2 = _implMakeLayer<Buffer::NeuralBuffer<8 , window * window * 8 , "SWAMP_downScale_2">>();
                downScale3 = _implMakeLayer<Buffer::NeuralBuffer<8 , window * window * 8 , "SWAMP_downScale_3">>();

                upScale1 = _implMakeLayer<Buffer::NeuralBuffer<8 , window * window * 8 , "SWAMP_upScale_1">>();
                upScale2 = _implMakeLayer<Buffer::NeuralBuffer<8 , window * window * 8 , "SWAMP_upScale_2">>();
                upScale3 = _implMakeLayer<Buffer::NeuralBuffer<16 , window * window * 8 , "SWAMP_upScale_3">>();

                const VkExtent2D base = context->getResolutionExtent();

                {
                    Buffer::DeviceReadableBuffer::CreateInfo info{};
                    info.context = context;
                    info.size = sizeof(::AI::SWAMP::GeneralInfo);
                    info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;

                    ::AI::SWAMP::GeneralInfo data{};
                    data.width = base.width;
                    data.height = base.height;

                    generalBuffer = std::make_shared<Buffer::DeviceReadableBuffer>(info , &data);
                }

                {
                    std::array<::AI::SWAMP::Cascade , slotCount> cascade{};

                    uint32_t offset = 0;
                    for(uint32_t slot = 0; slot < slotCount; slot++)
                    {
                        const VkExtent2D extent = levelExtent(base , slotLevel(slot));
                        cascade[slot].width = extent.width;
                        cascade[slot].height = extent.height;
                        cascade[slot].offset = offset;
                        offset += extent.width * extent.height;
                    }

                    {
                        Buffer::DeviceStaticBuffer::CreateInfo info{};
                        info.context = context;
                        info.size = sizeof(::AI::SWAMP::Cascade) * slotCount;
                        info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;

                        cascadeBuffer = std::make_shared<Buffer::DeviceStaticBuffer>(info , cascade.data());
                    }

                    {
                        Buffer::DeviceStaticBuffer::CreateInfo info{};
                        info.context = context;
                        info.size = static_cast<VkDeviceSize>(sizeof(::AI::SWAMP::Weights)) * offset;
                        info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

                        translationBuffer = std::make_shared<Buffer::DeviceStaticBuffer>(info);
                    }
                }

                {
                    Buffer::DeviceStaticBuffer::CreateInfo info{};
                    info.context = context;
                    info.size = static_cast<VkDeviceSize>(sizeof(::AI::SWAMP::OutputWeights)) * base.width * base.height;
                    info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

                    resultedOutput = std::make_shared<Buffer::DeviceStaticBuffer>(info);
                }

                {
                    const auto rgba = _implImageInfo(context , base , VK_FORMAT_R16G16B16A16_SFLOAT);
                    const auto rg = _implImageInfo(context , base , VK_FORMAT_R32G32_SFLOAT);
                    const auto indirectRgba = _implImageInfo(context , Source::indirectExtent(base) , VK_FORMAT_R16G16B16A16_SFLOAT);
                    const auto indirectRg = _implImageInfo(context , Source::indirectExtent(base) , VK_FORMAT_R32G32_SFLOAT);

                    for(uint32_t i = 0; i < 2; i++)
                    {
                        accumulatedDiffuse[i] = std::make_shared<Image::FrameTarget>(rgba);
                        accumulatedIndirect[i] = std::make_shared<Image::FrameTarget>(indirectRgba);
                        diffuseVariancePool[i] = std::make_shared<Image::FrameTarget>(rg);
                        indirectVariancePool[i] = std::make_shared<Image::FrameTarget>(indirectRg);
                        diffuseResult[i] = std::make_shared<Image::FrameTarget>(rgba);
                        indirectResult[i] = std::make_shared<Image::FrameTarget>(rgba);
                    }
                }

                {
                    const auto result = _implAddSource(generalBuffer.get() , "SWAMPGeneral");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(cascadeBuffer.get() , "SWAMPCascade");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(translationBuffer.get() , "SWAMPTranslation");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(resultedOutput.get() , "SWAMPOutput");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddLayerSources(downScale1 , "SWAMPdown1");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddLayerSources(downScale2 , "SWAMPdown2");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddLayerSources(downScale3 , "SWAMPdown3");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddLayerSources(upScale1 , "SWAMPup1");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddLayerSources(upScale2 , "SWAMPup2");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddLayerSources(upScale3 , "SWAMPup3");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(accumulatedDiffuse , "SWAMPAccumDiffuse");   // SWAMPAccumDiffuse_0 , SWAMPAccumDiffuse_1
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(accumulatedIndirect , "SWAMPAccumIndirect");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(diffuseVariancePool , "SWAMPDiffuseVariance");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(indirectVariancePool , "SWAMPIndirectVariance");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(diffuseResult , "SWAMPDiffuseResult");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(indirectResult , "SWAMPIndirectResult");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = CreateDescriptorBuffer_Layouts();
                    MOX_CHECK_RESULT(result)
                }
            }
            catch(std::exception &e)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , "failed to create SWAMP sources , please check the logs above");
            }

            {
                TranslateType function = [&](VkCommandBuffer& cmd , const TranslationType type) -> void{_implTranslate(cmd , type);};
                const auto result = _implAddFunction(function , TranslateTypeName);
                MOX_CHECK_RESULT(result)
            }

            {
                ProcessAdam function = [&](VkCommandBuffer& cmd) -> void{_implAdam(cmd);};
                const auto result = _implAddFunction(function , ProcessAdamName);
                MOX_CHECK_RESULT(result)
            }

            {
                RequestAnnulment function = [&](VkCommandBuffer& cmd) -> void{_implAnnulment(cmd);};
                const auto result = _implAddFunction(function , RequestAnnulmentName);
                MOX_CHECK_RESULT(result)
            }

            {
                RequestLayerBarrier function = [&](VkCommandBuffer& cmd) -> void{_implLayerBarrier(cmd);};
                const auto result = _implAddFunction(function , RequestLayerBarrierName);
                MOX_CHECK_RESULT(result)
            }

            {
                RequestPassBarrier function = [&](VkCommandBuffer& cmd) -> void{_implPassBarrier(cmd);};
                const auto result = _implAddFunction(function , RequestPassBarrierName);
                MOX_CHECK_RESULT(result)
            }

            return {};
        }

        // between the dispatches of the layers of ONE pass
        [[gnu::hot]] static void _implLayerBarrier(VkCommandBuffer& cmd) noexcept
        {
            VkMemoryBarrier2 barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;

            VkDependencyInfo dependency{};
            dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dependency.memoryBarrierCount = 1;
            dependency.pMemoryBarriers = &barrier;
            vkCmdPipelineBarrier2(cmd , &dependency);
        }

        // after the LAST dispatch of the pass : the results are visible to the next nodes of any stage
        [[gnu::hot]] static void _implPassBarrier(VkCommandBuffer& cmd) noexcept
        {
            VkMemoryBarrier2 barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;

            VkDependencyInfo dependency{};
            dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dependency.memoryBarrierCount = 1;
            dependency.pMemoryBarriers = &barrier;
            vkCmdPipelineBarrier2(cmd , &dependency);
        }

        [[gnu::hot]] void _implAnnulment(VkCommandBuffer& cmd) noexcept
        {
            downScale1->annulment(cmd);
            downScale2->annulment(cmd);
            downScale3->annulment(cmd);

            upScale1->annulment(cmd);
            upScale2->annulment(cmd);
            upScale3->annulment(cmd);
        }

        [[gnu::hot]] void _implAdam(VkCommandBuffer& cmd) noexcept
        {
            downScale1->adamStep(cmd , generalBuffer.get());
            downScale2->adamStep(cmd , generalBuffer.get());
            downScale3->adamStep(cmd , generalBuffer.get());

            upScale1->adamStep(cmd , generalBuffer.get());
            upScale2->adamStep(cmd , generalBuffer.get());
            upScale3->adamStep(cmd , generalBuffer.get());

            static constexpr std::uint32_t LOOK_AT_LOSS_EVERY_FRAMES = 120;
            if(++lossFrames >= LOOK_AT_LOSS_EVERY_FRAMES)
            {
                lossFrames = 0;
                logLoss();
            }
        }

        [[gnu::hot]] void _implTranslate(VkCommandBuffer& cmd , const TranslationType type) noexcept
        {
            if(type == TranslationType::ToRowMajor)
            {
                downScale1->translate_RowMajor(cmd);
                downScale2->translate_RowMajor(cmd);
                downScale3->translate_RowMajor(cmd);

                upScale1->translate_RowMajor(cmd);
                upScale2->translate_RowMajor(cmd);
                upScale3->translate_RowMajor(cmd);
            }
            else
            {
                downScale1->translate_DriverOptimal(cmd);
                downScale2->translate_DriverOptimal(cmd);
                downScale3->translate_DriverOptimal(cmd);

                upScale1->translate_DriverOptimal(cmd);
                upScale2->translate_DriverOptimal(cmd);
                upScale3->translate_DriverOptimal(cmd);
            }
        }
    };

    MOX_REGISTRATE_SOURCE_CLUSTER(SWAMP)
    MOX_DECLARE_PTR_STRUCTURE(SWAMP)

}
}
}