#pragma once

#include "../moxNode/NodePass.hpp"
#include "../moxSourceCluster/SceneImages.hpp"
#include "../moxSourceCluster/SceneBuffers.hpp"
#include "../AI/MUD/MUD.hpp"

namespace mox
{
namespace Passes
{
    class MUDPass : public NodePass
    {
    public:

        SetTypicalOperators(MUDPass)

        struct CreateInfo
        {
            std::string path_S;
            moxContext2* _Nonnull context;
        };

        explicit MUDPass(const CreateInfo& info) : NodePass(info.context , "MUDPass")
        {
            const std::filesystem::path file = info.path_S + ".mox";
            const auto result = initFile(file);
            if(!result.has_value())
            {
                engineLogger(result);
                processDelete();
                THROW_MESSAGE;
            }
            inputData = info;
        }

        MOX_NO_DISCARD virtual ErrorDataOutput<void> initPass() noexcept override
        {
            return _implCreatePipe();
        }

        virtual bool requestExecution() const noexcept override
        {
            const auto features = requestFeatures();
            return features.MUD;
        }

        virtual ErrorDataOutput<void> executePass(VkCommandBuffer &cmd) noexcept override
        __attribute__((nonnull))
        {
            
            bindAutoDescriptorBuffers(cmd , VK_PIPELINE_BIND_POINT_COMPUTE , pipe->layout.get());
            const auto result = bindBarrier(cmd);
            MOX_CHECK_RESULT(result)

            for(uint32_t i = 0 ; i < 6 ; i++)
            {
                vkCmdPushConstants(cmd , pipe->layout->layout , VK_SHADER_STAGE_COMPUTE_BIT , 0 , sizeof(uint32_t) , &i);
                VkShaderEXT shaders[1] = {pipe->shaders[0]->shader};
                VkShaderStageFlagBits stage[1] = {VK_SHADER_STAGE_COMPUTE_BIT};

                // the layer runs on the level of the slot that it writes ( the last layer writes the images : the full resolution )
                const uint32_t level = i < Source::AI::MUD::slotCount ? Source::AI::MUD::slotLevel(i) : 0u;
                const VkExtent2D extent = Source::AI::MUD::levelExtent(context->getResolutionExtent() , level);
                const std::uint32_t x = (extent.width + 7) / 8;
                const std::uint32_t y = (extent.height + 7) / 8;
                cmdBindShadersEXT(cmd , 1 , stage , shaders);

                vkCmdDispatch(cmd , x , y , 1 );

                // the next layer reads what this one has written
                layerBarrier(cmd);

                shaders[0] = nullptr;

                cmdBindShadersEXT(cmd , 1 , stage , shaders);
            }

            passBarrier(cmd);

            return {};
        }

        ~MUDPass() noexcept
        {
            pipe = nullptr;
            requestFeatures = {};
            layerBarrier = {};
            passBarrier = {};
        }

    private:

        pShaderPipe2 pipe{};
        Source::AI::MUD::requestLayerBarrier layerBarrier{};
        Source::AI::MUD::requestPassBarrier passBarrier{};
        Source::SceneBuffers::RequestFeaturesFunctionType requestFeatures{};

        CreateInfo inputData{};

        MOX_NO_DISCARD ErrorDataOutput<void> _implCreatePipe() noexcept
        {
            try
            {

                pipe = std::make_shared<ShaderPipe2>(context);

                VkPushConstantRange range{};
                range.offset = 0;
                range.size = sizeof(uint32_t);
                range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

                {
                    const auto result = processPipe(pipe.get() , VK_SHADER_STAGE_COMPUTE_BIT , {range});
                    MOX_CHECK_RESULT(result)
                }

                {
                    ShaderObject2::CreateInfo info{};
                    info.context = context;
                    info.currentStage = VK_SHADER_STAGE_COMPUTE_BIT;
                    info.nextStage = 0;
                    info.filePath = inputData.path_S + ".hlsl";
                    info.layouts = pipe->getLayouts();
                    info.pushes = {range};

                    pipe->addShader(info);
                }

            }
            catch(std::exception &e)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , "failed to create MUDPass");
            }

            {
                const auto result = cSources[Source::SceneBuffers::Name].source->requestFunction<Source::SceneBuffers::RequestFeaturesFunctionType>(Source::SceneBuffers::RequestFeaturesFunctionName);
                MOX_CHECK_RESULT(result)
                requestFeatures = result.value();
            }

            {
                const auto result = cSources[Source::AI::MUD::Name].source->requestFunction<Source::AI::MUD::requestLayerBarrier>(Source::AI::MUD::requestLayerBarrierName);
                MOX_CHECK_RESULT(result)
                layerBarrier = result.value();
            }

            {
                const auto result = cSources[Source::AI::MUD::Name].source->requestFunction<Source::AI::MUD::requestPassBarrier>(Source::AI::MUD::requestPassBarrierName);
                MOX_CHECK_RESULT(result)
                passBarrier = result.value();
            }



            return {};
        }

    };

    MOX_DECLARE_PTR_STRUCTURE(MUDPass)
}
}
