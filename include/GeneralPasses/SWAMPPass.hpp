#pragma once
#include "../NodeFamily/NodeChild.hpp"

#include "../moxNode/NodePass.hpp"
#include "../moxSourceCluster/SceneImages.hpp"
#include "../moxSourceCluster/SceneBuffers.hpp"
#include "../AI/SWAMP/SWAMP.hpp"

namespace mox
{
namespace Passes
{
    class SWAMPPass : public utils::NodeChild
    {   
    public:

        SetTypicalOperators(SWAMPPass)

        struct CreateInfo
        {
            std::string path_S;
            moxContext2* _Nonnull context;
        };

        inline static const std::string Name = "SWAMPPass";

        explicit SWAMPPass(moxContext2* context , const MDL::MDLNode& node) : utils::NodeChild(context , node)
        {
            _implSetupInput(context , node);
        }

        explicit SWAMPPass(moxContext2* context , const MDL::MDLNode& node , ConditionFunction&& function) : utils::NodeChild(context , node , std::move(function))
        {
            _implSetupInput(context , node);
        }

        void _implSetupInput(moxContext2* context , [[maybe_unused]] const MDL::MDLNode& node)
        {
            inputData.context = context;
            inputData.path_S = NodeShaderStem();
        }

        MOX_NO_DISCARD virtual ErrorDataOutput<void> initPass() noexcept override
        {
            return _implCreatePipe();
        }

        virtual bool requestExecution() const noexcept override
        {
            const auto features = requestFeatures();
            return features.SWAMP;
        }

        virtual ErrorDataOutput<void> executePass(VkCommandBuffer &cmd) noexcept override
        __attribute__((nonnull))
        {
            
            bindAutoDescriptorBuffers(cmd , VK_PIPELINE_BIND_POINT_COMPUTE , pipe->layout.get());
            const auto result = bindBarrier(cmd);
            MOX_CHECK_RESULT(result)

            for(uint32_t i = 2 ; i <= 6 ; i++)
            {
                vkCmdPushConstants(cmd , pipe->layout->layout , VK_SHADER_STAGE_COMPUTE_BIT , 0 , sizeof(uint32_t) , &i);
                VkShaderEXT shaders[1] = {pipe->shaders[0]->shader};
                VkShaderStageFlagBits stage[1] = {VK_SHADER_STAGE_COMPUTE_BIT};

                // the layer runs on the level of the slot that it writes ( the last layer : the full resolution )
                const uint32_t slot = i - 1u;
                const uint32_t level = slot < Source::AI::SWAMP::slotCount ? Source::AI::SWAMP::slotLevel(slot) : 0u;
                const VkExtent2D extent = Source::AI::SWAMP::levelExtent(context->getResolutionExtent() , level);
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

        ~SWAMPPass() noexcept
        {
            pipe = nullptr;
            requestFeatures = {};
            layerBarrier = {};
            passBarrier = {};
        }

    private:

        pShaderPipe2 pipe{};
        Source::AI::SWAMP::RequestLayerBarrier layerBarrier{};
        Source::AI::SWAMP::RequestPassBarrier passBarrier{};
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
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , "failed to create SWAMPPass");
            }

            {
                const auto result = cSources[Source::SceneBuffers::Name].source->requestFunction<Source::SceneBuffers::RequestFeaturesFunctionType>(Source::SceneBuffers::RequestFeaturesFunctionName);
                MOX_CHECK_RESULT(result)
                requestFeatures = result.value();
            }

            {
                const auto result = cSources[Source::AI::SWAMP::Name].source->requestFunction<Source::AI::SWAMP::RequestLayerBarrier>(Source::AI::SWAMP::RequestLayerBarrierName);
                MOX_CHECK_RESULT(result)
                layerBarrier = result.value();
            }

            {
                const auto result = cSources[Source::AI::SWAMP::Name].source->requestFunction<Source::AI::SWAMP::RequestPassBarrier>(Source::AI::SWAMP::RequestPassBarrierName);
                MOX_CHECK_RESULT(result)
                passBarrier = result.value();
            }



            return {};
        }
    
    };

    MOX_DECLARE_PTR_STRUCTURE(SWAMPPass)
    MOX_REGISTRATE_NODE_CHILD(SWAMPPass)
}
}