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

        inline static const std::string_view Name = "JDU";
        
        Buffer::pNeuralBuffer<128 , 272 , "JDU_input_Layer"> inputLayer;
        Buffer::pNeuralBuffer<128 , 128 , "JDU_hidden_layer"> hiddenLayer;
        Buffer::pNeuralBuffer<16 , 128 ,"JDU_output_layer"> outputLayer;

        Buffer::pDeviceReadableBuffer JDUGeneral{};
        std::array<Image::pFrameTarget , 2> indirectrPools{};
        // the history of the net ( ping pong ) : xy = the moments of the luminance , z = the count of the history , w = the hit distance . the same job as variancePool of NKPD
        std::array<Image::pFrameTarget , 2> historyPools{};

        using requestTranslate = std::function<void(VkCommandBuffer& , const mox::Source::AI::JDU::TranslateType)>;
        using requestAnnulment = std::function<void(VkCommandBuffer&)>;

        using requestAdam = std::function<void(VkCommandBuffer&)>;
        inline static const std::string requestAdamInputName = "__MOX_JDU_REQUEST_ADAM_INPUT__";
        inline static const std::string requestAdamHiddenName = "__MOX_JDU_REQUEST_ADAM_HIDDEN__";
        inline static const std::string requestAdamOutputName = "__MOX_JDU_REQUEST_ADAM_OUTPUT__";

        inline static const std::string requestTranslateName = "__MOX_JDU_REQUEST_TRANSLATE_TO_NAME__";
        inline static const std::string requestAnnulmentName = "__MOX_JDU_REQUEST_ANNULMENT__";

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
                    Buffer::NeuralBuffer<128 , 272 , "JDU_input_Layer">::CreateInfo info{};
                    info.context = context;
                    info.needsToWriteFile = true;

                    inputLayer = std::make_shared<Buffer::NeuralBuffer<128 , 272 , "JDU_input_Layer">>(info);
                }

                {
                    Buffer::NeuralBuffer<128 , 128 , "JDU_hidden_layer">::CreateInfo info{};
                    info.context = context;
                    info.needsToWriteFile = true;

                    hiddenLayer = std::make_shared<Buffer::NeuralBuffer<128 , 128 , "JDU_hidden_layer">>(info);
                }

                {
                    Buffer::NeuralBuffer<16 , 128 , "JDU_output_layer">::CreateInfo info{};
                    info.context = context;
                    info.needsToWriteFile = true;

                    outputLayer = std::make_shared<Buffer::NeuralBuffer<16 , 128 , "JDU_output_layer">>(info);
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
                    info.imageType = VK_IMAGE_TYPE_2D;
                    info.viewType = VK_IMAGE_VIEW_TYPE_2D;
                    info.aspect = VK_IMAGE_ASPECT_COLOR_BIT;

                    info.extent = Source::JDUExtent(context->getResolutionExtent());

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
                        std::vector<DescriptorData2> data(26);
                        data[0] = DescriptorData2::createData(JDUGeneral.get() , VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 0 , 0 );
                        inputLayer->addBindings(data , 1);
                        hiddenLayer->addBindings(data , 8);
                        outputLayer->addBindings(data , 15);
                        data[22] = DescriptorData2::createData(indirectrPools[id].get() , VK_DESCRIPTOR_TYPE_STORAGE_IMAGE , 22 , 0);
                        data[23] = DescriptorData2::createData(indirectrPools[!id].get() , VK_DESCRIPTOR_TYPE_STORAGE_IMAGE , 23 , 0);
                        data[24] = DescriptorData2::createData(historyPools[id].get() , VK_DESCRIPTOR_TYPE_STORAGE_IMAGE , 24 , 0);
                        data[25] = DescriptorData2::createData(historyPools[!id].get() , VK_DESCRIPTOR_TYPE_STORAGE_IMAGE , 25 , 0);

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
                requestAdam function = [&](VkCommandBuffer& cmd) -> void{_implAdamInput(cmd);};
                const auto result = _implAddFunction(function , requestAdamInputName);
                MOX_CHECK_RESULT(result)
            }

            {
                requestAdam function = [&](VkCommandBuffer& cmd) -> void{_implAdamHidden(cmd);};
                const auto result = _implAddFunction(function , requestAdamHiddenName);
                MOX_CHECK_RESULT(result)
            }

            {
                requestAdam function = [&](VkCommandBuffer& cmd) -> void{_implAdamOutput(cmd);};
                const auto result = _implAddFunction(function , requestAdamOutputName);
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

        // one pass = the same layer of both nets : every net has its own counters ( the number of the valid samples is its own )
        [[gnu::hot]] void _implAdamInput(VkCommandBuffer& cmd) noexcept
        {
            inputLayer->adamStep(cmd , JDUGeneral.get());
        }

        [[gnu::hot]] void _implAdamHidden(VkCommandBuffer& cmd) noexcept
        {
            hiddenLayer->adamStep(cmd , JDUGeneral.get());
        }

        [[gnu::hot]] void _implAdamOutput(VkCommandBuffer& cmd) noexcept
        {
            outputLayer->adamStep(cmd , JDUGeneral.get());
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