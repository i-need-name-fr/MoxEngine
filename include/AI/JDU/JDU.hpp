#pragma once

#include "../NeuralBuffer/NeuralBuffer.hpp"
#include "../../moxSourceCluster/SourceCluster.hpp"
#include "../../moxSourceCluster/IndirectExtent.hpp"

namespace mox
{
namespace Source
{
namespace AI
{
    class JDU : public SourceCluster
    {
    public:
        enum class TranslateType
        {
            ToRowMajor,
            ToOptimal
        };

        inline static const std::string Name = "JDU";

        inline static constexpr float LEARNING_RATE = 1e-4f;   
        
        Buffer::pNeuralBuffer<MOX_JDU_NEURONS , MOX_JDU_INPUT , "JDU_input_Layer"> inputLayer;
        Buffer::pNeuralBuffer<MOX_JDU_NEURONS , MOX_JDU_NEURONS , "JDU_hidden_layer"> hiddenLayer;
        Buffer::pNeuralBuffer<16 , MOX_JDU_NEURONS , "JDU_output_layer"> outputLayer;

        Buffer::pDeviceReadableBuffer JDUGeneral{};
        std::array<Image::pFrameTarget , 2> indirectrPools{};
        std::array<Image::pFrameTarget , 2> historyPools{};

        using requestTranslate = std::function<void(VkCommandBuffer& , const mox::Source::AI::JDU::TranslateType)>;
        using requestAnnulment = std::function<void(VkCommandBuffer&)>;

        using requestAdam = std::function<void(VkCommandBuffer&)>;
        inline static const std::string requestAdamName = "__MOX_JDU_REQUEST_ADAM__";

        inline static const std::string requestTranslateName = "__MOX_JDU_REQUEST_TRANSLATE_TO_NAME__";
        inline static const std::string requestAnnulmentName = "__MOX_JDU_REQUEST_ANNULMENT__";

        void logLoss() noexcept
        {
            const auto data = JDUGeneral->getBuffetDataSingular<::AI::JDU::GeneralData>();
            if(data.lossStep == 0 || data.lossStep == lastLossStep) return;   // there is no full window yet , or it is in the log already
            lastLossStep = data.lossStep;

            const float gain = data.baseReport > 0.0f ? data.lossReport / data.baseReport : 0.0f;

            // the same by the groups : 0 , 1 = the history of the pixel is valid / there is none ( the disocclusion ) ; 2 , 3 = the teacher ( NKPD ) has a long history in the pixel ( sure ) / has not ( unsure ) .
            // for every group : the share of the samples and net / raw . a sample is in one of 0 , 1 and in one of 2 , 3
            const float totalHistory = static_cast<float>(data.catCountReport[0] + data.catCountReport[1]);
            const float totalTeacher = static_cast<float>(data.catCountReport[2] + data.catCountReport[3]);
            const auto groupGain = [&](const int group) -> float
            {
                return data.catBaseReport[group] > 0.0f ? data.catLossReport[group] / data.catBaseReport[group] : 0.0f;
            };
            const auto groupShare = [&](const int group , const float total) -> float
            {
                return total > 0.0f ? 100.0f * static_cast<float>(data.catCountReport[group]) / total : 0.0f;
            };

            engineLogger(std::format("[ JDU ] step {:>7} | loss {:.5f} | raw cell {:.5f} | net / raw {:.2f} | ideal lum {:.4f} | with history {:.0f}% : {:.2f} | no history {:.0f}% : {:.2f} | teacher sure {:.0f}% : {:.2f} | teacher unsure {:.0f}% : {:.2f}" ,
                data.lossStep , data.lossReport , data.baseReport , gain , data.lumReport ,
                groupShare(0 , totalHistory) , groupGain(0) , groupShare(1 , totalHistory) , groupGain(1) ,
                groupShare(2 , totalTeacher) , groupGain(2) , groupShare(3 , totalTeacher) , groupGain(3)));
        }

        void cleanImages(VkCommandBuffer& cmd) noexcept
        {
            if(historyCleared || !cmd) return;
            historyCleared = true;

            const std::array<Image::FrameTarget* , 4> images = {indirectrPools[0].get() , indirectrPools[1].get() , historyPools[0].get() , historyPools[1].get()};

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

        explicit JDU(moxContext2* context) : SourceCluster(context , "JDU")
        {
            const auto result = _implInit();
            if(!result.has_value())
            {
                processDelete();
                engineLogger(result);
                THROW_MESSAGE;
            }
        }

        /*
        
        @brief

        basicallly this AI is upscaller and denoiser at the same time
        it reads the information from gBuffer as an input and outputs a weights
        same ask NKPD does
        however this AI is also and upscaller , therefore the resolution divisor for indirect can be 4ul for better performance

        JDU itself wont have radiance pool , but instead it will use it from NKPD

        IF ITS TRAINING
        
        the render goes for both images , indirectImage , rawSignal if its needed , and indirectPool
        indirectPool - FrameTarget that is responsible for holding real resolution of the image
        NKPD indirect will be only used as a training sample , since the JDU requires denoised image
        
        IF ITS NOT TRAINING

        the NKPD indirect wont be used , since the JDU will replace it? 

        NOTE:

        training will be set as a macros , if the macros enabled , the indirectImage becomes the same size as a diffuseImage

        */
        ~JDU() noexcept
        {
            processDelete();
        }

    private:

        bool historyCleared{false};
        std::uint32_t lossFrames{0};      // the frames since the last look at the loss
        std::uint32_t lastLossStep{0};    // the step of the last loss that is in the log

        void processDelete() noexcept override
        {
            inputLayer = nullptr;
            hiddenLayer = nullptr;
            outputLayer = nullptr;

            JDUGeneral = nullptr;

            indirectrPools[0] = nullptr;
            indirectrPools[1] = nullptr;

            historyPools[0] = nullptr;
            historyPools[1] = nullptr;

            SourceCluster::processDelete();
        }


        // the 7 sources of one layer : the names are  <prefix><the name of the buffer> , prefix is input / hidden / output ( the names of NKPD.hlsl )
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

        MOX_NO_DISCARD ErrorDataOutput<void> _implInit() noexcept
        {   
            try
            {

                {
                    Buffer::NeuralBuffer<MOX_JDU_NEURONS , MOX_JDU_INPUT , "JDU_input_Layer">::CreateInfo info{};
                    info.context = context;
                    #if MOX_JDU_DEBUG
                        info.needsToWriteFile = false;
                    #else
                        info.needsToWriteFile = true;
                    #endif
                    info.learningRate = LEARNING_RATE;

                    inputLayer = std::make_shared<Buffer::NeuralBuffer<MOX_JDU_NEURONS , MOX_JDU_INPUT , "JDU_input_Layer">>(info);
                }

                {
                    Buffer::NeuralBuffer<MOX_JDU_NEURONS , MOX_JDU_NEURONS , "JDU_hidden_layer">::CreateInfo info{};
                    info.context = context;
                    #if MOX_JDU_DEBUG
                        info.needsToWriteFile = false;
                    #else
                        info.needsToWriteFile = true;
                    #endif
                    info.learningRate = LEARNING_RATE;

                    hiddenLayer = std::make_shared<Buffer::NeuralBuffer<MOX_JDU_NEURONS , MOX_JDU_NEURONS , "JDU_hidden_layer">>(info);
                }

                {
                    Buffer::NeuralBuffer<16 , MOX_JDU_NEURONS , "JDU_output_layer">::CreateInfo info{};
                    info.context = context;
                    #if MOX_JDU_DEBUG
                        info.needsToWriteFile = false;
                    #else
                        info.needsToWriteFile = true;
                    #endif
                    info.learningRate = LEARNING_RATE;

                    outputLayer = std::make_shared<Buffer::NeuralBuffer<16 , MOX_JDU_NEURONS , "JDU_output_layer">>(info);
                }

                {
                    Buffer::DeviceReadableBuffer::CreateInfo info{};
                    info.context = context;
                    info.size = sizeof(::AI::JDU::GeneralData);
                    info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;

                    ::AI::JDU::GeneralData data{};
                    data.width = context->getResolutionExtent().width;
                    data.height = context->getResolutionExtent().height;
                    data.stepCount = 0;
                    data.validCount = 0;

                    JDUGeneral = std::make_shared<Buffer::DeviceReadableBuffer>(info , &data);
                }                

                {
                    Image::FrameTarget::CreateInfo info{};

                    info.imageFormat = VK_FORMAT_R16G16B16A16_SFLOAT;

                    info.context = context;
                    info.imageUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
                    info.imageType = VK_IMAGE_TYPE_2D;
                    info.viewType = VK_IMAGE_VIEW_TYPE_2D;
                    info.aspect = VK_IMAGE_ASPECT_COLOR_BIT;

#if MOX_JDU_TRAINING_REQUIRED
                    // the training : the pool ( the raw signal ) and the history are of the resolution that the net is trained for
                    const VkExtent2D poolExtent = Source::JDUExtent(context->getResolutionExtent());
                    const VkExtent2D historyExtent = poolExtent;
#else
                    // no training : the pool is not used ( indirectImage is the raw signal ) : one texel . the history lies on the grid of indirectImage ( jduSize of JDU.hlsl )
                    const VkExtent2D poolExtent = {1u , 1u};
                    const VkExtent2D historyExtent = Source::indirectExtent(context->getResolutionExtent());
#endif
                    info.extent = poolExtent;

                    info.clear.float32[0] = 0.0f;
                    info.clear.float32[1] = 0.0f;
                    info.clear.float32[2] = 0.0f;
                    info.clear.float32[3] = 0.0f;

                    info.layerCount = 1;
                    info.mipMapCount = 1;

                    indirectrPools[0] = std::make_shared<Image::FrameTarget>(info);
                    indirectrPools[1] = std::make_shared<Image::FrameTarget>(info);

                    // the history : the moments and the count need the precision of the float32 ( the same format as variancePool of NKPD )
                    info.imageFormat = VK_FORMAT_R32G32B32A32_SFLOAT;
                    info.extent = historyExtent;
                    historyPools[0] = std::make_shared<Image::FrameTarget>(info);
                    historyPools[1] = std::make_shared<Image::FrameTarget>(info);
                }

                {
                    const auto result = _implAddSource(historyPools , "jduHistory");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(indirectrPools , "indirectPool"); // variancePool_0 , variancePool_1
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(JDUGeneral.get() , "JDUGeneral" );
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddLayerSources(inputLayer , "input");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddLayerSources(hiddenLayer , "hidden");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddLayerSources(outputLayer , "output");
                    MOX_CHECK_RESULT(result)
                }

                {
                    std::vector<DescriptorLayoutData> data(26);
                    data[0]= {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 1};

                    data[1]= {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 1};
                    data[2]= {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 1};
                    data[3]= {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER , 1};
                    data[4]= {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 1};
                    data[5]= {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 1};
                    data[6]= {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER , 1};
                    data[7]= {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 1};

                    data[8]= {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 1};
                    data[9]= {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 1};
                    data[10]= {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER , 1};
                    data[11]= {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 1};
                    data[12]= {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 1};
                    data[13]= {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER , 1};
                    data[14]= {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 1};

                    data[15]= {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 1};
                    data[16]= {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 1};
                    data[17]= {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER , 1};
                    data[18]= {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 1};
                    data[19]= {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 1};
                    data[20]= {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER , 1};
                    data[21]= {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 1};

                    data[22]= {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE , 1};
                    data[23]= {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE , 1};

                    data[24]= {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE , 1};
                    data[25]= {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE , 1};

                    DescriptorLayout::CreateInfo info{};
                    info.context = context;
                    info.data =data;
                    info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
                    info.stage = VK_SHADER_STAGE_ALL;
                    info.pNext = nullptr;

                    dlayouts.push_back(std::make_shared<DescriptorLayout>(info));
                }

                {
                    for(const auto id : {0 , 1})
                    {
                        std::vector<DescriptorData2> data;
                        data.reserve(26);
                        data.push_back(DescriptorData2::createData(JDUGeneral.get() , VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 0 , 0 ));
                        inputLayer->addBindings(data , 1);
                        hiddenLayer->addBindings(data , 8);
                        outputLayer->addBindings(data , 15);
                        data.push_back(DescriptorData2::createData(indirectrPools[id].get() , VK_DESCRIPTOR_TYPE_STORAGE_IMAGE , 22 , 0));
                        data.push_back(DescriptorData2::createData(indirectrPools[!id].get() , VK_DESCRIPTOR_TYPE_STORAGE_IMAGE , 23 , 0));
                        data.push_back(DescriptorData2::createData(historyPools[id].get() , VK_DESCRIPTOR_TYPE_STORAGE_IMAGE , 24 , 0));
                        data.push_back(DescriptorData2::createData(historyPools[!id].get() , VK_DESCRIPTOR_TYPE_STORAGE_IMAGE , 25 , 0));

                        DescriptorBuffer2::CreateInfo info{};
                        info.context = context;
                        info.layout = dlayouts[0].get();
                        info.data = data;
                        dbuffers.push_back(std::make_shared<DescriptorBuffer2>(info));
                    }

                }

                containsPingPong = true;
            }
            catch(std::exception &e)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL ,"failed to create JDU sources , please check the logs above");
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

            return {};
        }

        [[gnu::hot]] void _implAnnulment(VkCommandBuffer& cmd) noexcept
        {
            inputLayer->annulment(cmd);
            hiddenLayer->annulment(cmd);
            outputLayer->annulment(cmd);
        }

        // one step of Adam for all the 3 layers ( JDUGeneral holds the counters : the step and the number of the valid samples )
        [[gnu::hot]] void _implAdam(VkCommandBuffer& cmd) noexcept
        {
            inputLayer->adamStep(cmd , JDUGeneral.get());
            hiddenLayer->adamStep(cmd , JDUGeneral.get());
            outputLayer->adamStep(cmd , JDUGeneral.get());

            static constexpr std::uint32_t LOOK_AT_LOSS_EVERY_FRAMES = 120;
            if(++lossFrames >= LOOK_AT_LOSS_EVERY_FRAMES)
            {
                lossFrames = 0;
                logLoss();
            }
        }

        // all the 3 layers change the layout of the weights and gradients ( the same as NRC , but 3 layers )
        [[gnu::hot]] void _implTranslate(VkCommandBuffer& cmd , const TranslateType type) noexcept
        {
            if(type == TranslateType::ToRowMajor)
            {
                inputLayer->translate_RowMajor(cmd);
                hiddenLayer->translate_RowMajor(cmd);
                outputLayer->translate_RowMajor(cmd);
            }
            else
            {
                inputLayer->translate_DriverOptimal(cmd);
                hiddenLayer->translate_DriverOptimal(cmd);
                outputLayer->translate_DriverOptimal(cmd);
            }
        }


    };

    MOX_DECLARE_PTR_STRUCTURE(JDU)
}
}
}