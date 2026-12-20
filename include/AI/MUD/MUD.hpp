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
    class MUD final : public mox::MDL::MDLAutoCluster
    {
    public:

        enum class TranslateType
        {
            ToRowMajor,
            ToOptimal
        };

        inline static const std::string Name = "MUD";

        inline static constexpr float LEARNING_RATE = 1e-4f;

        inline static constexpr uint32_t window = 3ul;

        inline static constexpr uint32_t levelCount = MOX_MUD_LEVEL_COUNT;

        // every level is poolFactor times smaller than the last one on every axis ( the pooling over poolFactor x poolFactor pixels ) . the same number is POOL in MUD.hlsl
        inline static constexpr uint32_t poolFactor = 4ul;

        inline static constexpr uint32_t slotCount = levelCount * 2ul - 1ul;

        // still have to decide how many inputs there should be , the least amount
        // but probably diffuse.xyz , indirect.xyz , diff with history , but proably will be smth like 11 or less
        // diffuse , indirect .xyz both             - 6
        // lengths as a diff from history           - 8
        Buffer::pNeuralBuffer<8 , 112, "downScale_1"> downScale1; 
        Buffer::pNeuralBuffer<8 , window * window * 8, "downScale_2"> downScale2;
        Buffer::pNeuralBuffer<8 , window * window * 8, "downScale_3"> downScale3; // last downscale buffer

        Buffer::pNeuralBuffer<8 , window * window * 8, "upScale_1"> upScale1;
        Buffer::pNeuralBuffer<8 , window * window * 8, "upScale_2"> upScale2;
        Buffer::pNeuralBuffer<32 , window * window * 8, "upScale_3"> upScale3; //outputs the weights : 9 diffuse + 9 indirect , the rest is free

        Buffer::pDeviceReadableBuffer generalBuffer{};      // ::AI::MUD::GeneralInfo
        Buffer::pDeviceReadableBuffer cascadeBuffer{};      // ::AI::MUD::Cascade [slotCount] : width , height and the offset of every slot in the translationBuffer
        Buffer::pDeviceReadableBuffer translationBuffer{};  // ::AI::MUD::Weights : one linear buffer for the outputs ( z ) of all the slots , between the layers

        // the denoised diffuse of the full resolution ( ping pong ) : the last layer writes it , it is also the history of the next frame . diffuseImage stays the raw signal
        // the last layer reads the neighbours of diffuseImage , so it can not write there ( the race between the threads )
        std::array<Image::pFrameTarget , 2> diffuseResult{};
        // the same for the indirect light ( ping pong ) : the history of its temporal accumulation . the count of the history is the same one ( the alpha of diffuseResult )
        std::array<Image::pFrameTarget , 2> indirectResult{};
        // the moments of the luminance ( ping pong ) : ( mean , mean of the square ) of the raw diffuse and of the raw indirect , the noise feature of the net . the same accumulation as the history
        std::array<Image::pFrameTarget , 2> momentsResult{};
        // the accumulated signals of THIS frame : the first layer makes them once for every pixel , the last one reads up to 16 of them ( it made every one again before )
        Image::pFrameTarget accumDiffuse{};
        Image::pFrameTarget accumIndirect{};

        using requestTranslate = std::function<void(VkCommandBuffer& , const mox::Source::AI::MUD::TranslateType)>;
        using requestAnnulment = std::function<void(VkCommandBuffer&)>;
        using requestAdam = std::function<void(VkCommandBuffer&)>;
        using requestLayerBarrier = std::function<void(VkCommandBuffer&)>;
        using requestPassBarrier = std::function<void(VkCommandBuffer&)>;

        inline static const std::string requestAdamName = "__MOX_MUD_REQUEST_ADAM__";
        inline static const std::string requestTranslateName = "__MOX_MUD_REQUEST_TRANSLATE_TO_NAME__";
        inline static const std::string requestAnnulmentName = "__MOX_MUD_REQUEST_ANNULMENT__";
        inline static const std::string requestLayerBarrierName = "__MOX_MUD_REQUEST_LAYER_BARRIER__";
        inline static const std::string requestPassBarrierName = "__MOX_MUD_REQUEST_PASS_BARRIER__";

        // the mean loss of the last full window ( training.hlsl makes it every 256 steps of Adam ) : to the log once per window
        void logLoss() noexcept
        {
            const auto data = generalBuffer->getBuffetDataSingular<::AI::MUD::GeneralInfo>();
            if(data.lossStep == 0 || data.lossStep == lastLossStep) return;   // there is no full window yet , or it is in the log already
            lastLossStep = data.lossStep;

            engineLogger(std::format("[ MUD ] step {:>7} | loss {:.5f}" , data.lossStep , data.lossReport));
        }

        // the first frame : the history of diffuse is zero ( called from Core once , like cleanImages of JDU )
        void cleanImages(VkCommandBuffer& cmd) noexcept
        {
            if(imagesCleared || !cmd) return;
            imagesCleared = true;

            const std::array<Image::FrameTarget* , 6> images = {diffuseResult[0].get() , diffuseResult[1].get() , indirectResult[0].get() , indirectResult[1].get() , momentsResult[0].get() , momentsResult[1].get()};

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
        MOX_NO_DISCARD static constexpr uint32_t slotLevel(const uint32_t slot) noexcept
        {
            return slot < levelCount ? slot : (levelCount * 2ul - 2ul - slot);
        }

        explicit MUD(moxContext2* context) : mox::MDL::MDLAutoCluster(context , "MUD")
        {
            const auto result = _implInit();
            if(!result.has_value())
            {
                processDelete();
                engineLogger(result);
                THROW_MESSAGE;
            }
        }

        ~MUD() noexcept
        {
            processDelete();
        }

    private:

        bool imagesCleared{false};
        std::uint32_t lossFrames{0};      // the frames since the last look at the loss
        std::uint32_t lastLossStep{0};    // the step of the last loss that is in the log

        void processDelete() noexcept override
        {
            downScale1 = nullptr;
            downScale2 = nullptr;
            downScale3 = nullptr;

            upScale1 = nullptr;
            upScale2 = nullptr;
            upScale3 = nullptr;

            generalBuffer = nullptr;
            cascadeBuffer = nullptr;
            translationBuffer = nullptr;

            diffuseResult[0] = nullptr;
            diffuseResult[1] = nullptr;
            indirectResult[0] = nullptr;
            indirectResult[1] = nullptr;
            momentsResult[0] = nullptr;
            momentsResult[1] = nullptr;
            accumDiffuse = nullptr;
            accumIndirect = nullptr;

            SourceCluster::processDelete();
        }

        // the 7 sources of one layer : the names are <prefix><the name of the buffer> , the same as in JDU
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

        MOX_NO_DISCARD ErrorDataOutput<void> _implInit() noexcept
        {   
            try
            {
                downScale1 = _implMakeLayer<Buffer::NeuralBuffer<8 , 112 , "downScale_1">>();
                downScale2 = _implMakeLayer<Buffer::NeuralBuffer<8 , window * window * 8 , "downScale_2">>();
                downScale3 = _implMakeLayer<Buffer::NeuralBuffer<8 , window * window * 8 , "downScale_3">>();

                upScale1 = _implMakeLayer<Buffer::NeuralBuffer<8 , window * window * 8 , "upScale_1">>();
                upScale2 = _implMakeLayer<Buffer::NeuralBuffer<8 , window * window * 8 , "upScale_2">>();
                upScale3 = _implMakeLayer<Buffer::NeuralBuffer<32 , window * window * 8 , "upScale_3">>();

                // level 0 is the full resolution : the weights are also for diffuse
                const VkExtent2D base = context->getResolutionExtent();

                {
                    Buffer::DeviceReadableBuffer::CreateInfo info{};
                    info.context = context;
                    info.size = sizeof(::AI::MUD::GeneralInfo);
                    info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;

                    ::AI::MUD::GeneralInfo data{};
                    data.width = base.width;
                    data.height = base.height;
                    data.validCount = 0;
                    data.stepCount = 0;

                    generalBuffer = std::make_shared<Buffer::DeviceReadableBuffer>(info , &data);
                }

                {
                    std::array<::AI::MUD::Cascade , slotCount> cascade{};

                    uint32_t offset = 0;
                    for(uint32_t slot = 0; slot < slotCount; slot++)
                    {
                        const VkExtent2D extent = levelExtent(base , slotLevel(slot));
                        cascade[slot].width = extent.width;
                        cascade[slot].height = extent.height;
                        cascade[slot].offset = offset;
                        offset += extent.width * extent.height;
                    }

                    // offset is now the count of the pixels of all the slots : one Weights per pixel ( 8 halfs = z of the 8 neurons , the training : + 8 halfs = dz )
                    {
                        Buffer::DeviceReadableBuffer::CreateInfo info{};
                        info.context = context;
                        info.size = sizeof(::AI::MUD::Cascade) * slotCount;
                        info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;

                        cascadeBuffer = std::make_shared<Buffer::DeviceReadableBuffer>(info , cascade.data());
                    }

                    {
                        Buffer::DeviceReadableBuffer::CreateInfo info{};
                        info.context = context;
                        info.size = static_cast<VkDeviceSize>(sizeof(::AI::MUD::Weights)) * offset;
                        info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

                        translationBuffer = std::make_shared<Buffer::DeviceReadableBuffer>(info);
                    }
                }

                {
                    Image::FrameTarget::CreateInfo info{};
                    info.context = context;
                    info.imageFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
                    info.imageUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
                    info.imageType = VK_IMAGE_TYPE_2D;
                    info.viewType = VK_IMAGE_VIEW_TYPE_2D;
                    info.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
                    info.extent = base;
                    info.clear.float32[0] = 0.0f;
                    info.clear.float32[1] = 0.0f;
                    info.clear.float32[2] = 0.0f;
                    info.clear.float32[3] = 0.0f;
                    info.layerCount = 1;
                    info.mipMapCount = 1;

                    diffuseResult[0] = std::make_shared<Image::FrameTarget>(info);
                    diffuseResult[1] = std::make_shared<Image::FrameTarget>(info);
                    indirectResult[0] = std::make_shared<Image::FrameTarget>(info);
                    indirectResult[1] = std::make_shared<Image::FrameTarget>(info);
                    momentsResult[0] = std::make_shared<Image::FrameTarget>(info);
                    momentsResult[1] = std::make_shared<Image::FrameTarget>(info);
                    accumDiffuse = std::make_shared<Image::FrameTarget>(info);
                    accumIndirect = std::make_shared<Image::FrameTarget>(info);
                }

                {
                    const auto result = _implAddSource(generalBuffer.get() , "MUDGeneral");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(cascadeBuffer.get() , "MUDCascade");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(translationBuffer.get() , "MUDTranslation");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddLayerSources(downScale1 , "down1");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddLayerSources(downScale2 , "down2");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddLayerSources(downScale3 , "down3");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddLayerSources(upScale1 , "up1");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddLayerSources(upScale2 , "up2");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddLayerSources(upScale3 , "up3");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(diffuseResult , "MUDDiffuseResult");   // MUDDiffuseResult_0 , MUDDiffuseResult_1
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(indirectResult , "MUDIndirectResult");   // MUDIndirectResult_0 , MUDIndirectResult_1
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(momentsResult , "MUDMoments");   // MUDMoments_0 , MUDMoments_1
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(accumDiffuse.get() , "MUDAccumDiffuse");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(accumIndirect.get() , "MUDAccumIndirect");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = CreateDescriptorBuffer_Layouts();
                    MOX_CHECK_RESULT(result)
                }
            }
            catch(std::exception &e)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL ,"failed to create MUD sources , please check the logs above");
            }

            {
                requestTranslate function = [&](VkCommandBuffer& cmd , const TranslateType type) -> void{_implTranslate(cmd , type);};
                const auto result = _implAddFunction(function , requestTranslateName);
                MOX_CHECK_RESULT(result)
            }

            {
                requestAdam function = [&](VkCommandBuffer& cmd) -> void{_implAdam(cmd);};
                const auto result = _implAddFunction(function , requestAdamName);
                MOX_CHECK_RESULT(result)
            }

            {
                requestAnnulment function = [&](VkCommandBuffer& cmd) -> void{_implAnnulment(cmd);};
                const auto result = _implAddFunction(function , requestAnnulmentName);
                MOX_CHECK_RESULT(result)
            }

            {
                requestLayerBarrier function = [&](VkCommandBuffer& cmd) -> void{_implLayerBarrier(cmd);};
                const auto result = _implAddFunction(function , requestLayerBarrierName);
                MOX_CHECK_RESULT(result)
            }

            {
                requestPassBarrier function = [&](VkCommandBuffer& cmd) -> void{_implPassBarrier(cmd);};
                const auto result = _implAddFunction(function , requestPassBarrierName);
                MOX_CHECK_RESULT(result)
            }

            return {};
        }

        // between the dispatches of the layers of ONE pass ( forward or backward ) : the next layer reads what the previous one has written ( the buffers and the images of the pass )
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

        // after the LAST dispatch of the pass : the results ( diffuseResult , tmpDiffuseImage , the gradients ) are visible to the next nodes of any stage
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

        [[gnu::hot]] void _implTranslate(VkCommandBuffer& cmd , const TranslateType type) noexcept
        {
            if(type == TranslateType::ToRowMajor)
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

    MOX_REGISTRATE_SOURCE_CLUSTER(MUD)
    MOX_DECLARE_PTR_STRUCTURE(MUD)
}
}
}
