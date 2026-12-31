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
    class SWAMPBackstep : public utils::NodeChild
    {
    public:

        SetTypicalOperators(SWAMPBackstep)

        struct CreateInfo
        {
            std::string path_S;
            moxContext2* _Nonnull context;
        };

        inline static const std::string Name = "SWAMPBackstep";

        explicit SWAMPBackstep(moxContext2* context , const MDL::MDLNode& node) : utils::NodeChild(context , node)
        {
            _implSetupInput(context , node);
        }

        explicit SWAMPBackstep(moxContext2* context , const MDL::MDLNode& node , ConditionFunction&& function) : utils::NodeChild(context , node , std::move(function))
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
            annulment(cmd);
            bindAutoDescriptorBuffers(cmd , VK_PIPELINE_BIND_POINT_COMPUTE , pipe->layout.get());
            const auto result = bindBarrier(cmd);
            MOX_CHECK_RESULT(result)

            for(uint32_t i = 6 ; i >= 1 ; i--)   // the layers of backstep.hlsl : from the output one ( 6 ) to the first ( 1 )
            {
                vkCmdPushConstants(cmd , pipe->layout->layout , VK_SHADER_STAGE_COMPUTE_BIT , 0 , sizeof(uint32_t) , &i);
                VkShaderEXT shaders[1] = {pipe->shaders[0]->shader};
                VkShaderStageFlagBits stage[1] = {VK_SHADER_STAGE_COMPUTE_BIT};

                // the layer i has the weights over the slot i - 1 ( its output ) and writes dz into the slot i - 2 ( its input ) : the dispatch covers the BIGGER one
                const uint32_t outLevel = i - 1 < Source::AI::SWAMP::slotCount ? Source::AI::SWAMP::slotLevel(i - 1) : 0u;
                const uint32_t inLevel = i >= 2 ? Source::AI::SWAMP::slotLevel(i - 2) : outLevel;
                const uint32_t level = std::min(outLevel , inLevel);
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

            translate(cmd , Source::AI::SWAMP::TranslationType::ToRowMajor);
            adam(cmd);
            translate(cmd , Source::AI::SWAMP::TranslationType::ToOptimal);

            return {};
        }

        ~SWAMPBackstep() noexcept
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

        Source::AI::SWAMP::ProcessAdam adam{};
        Source::AI::SWAMP::TranslateType translate{};
        Source::AI::SWAMP::RequestAnnulment annulment{};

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
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , "failed to create SWAMPBackstep");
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

            {
                const auto result = cSources[Source::AI::SWAMP::Name].source->requestFunction<Source::AI::SWAMP::ProcessAdam>(Source::AI::SWAMP::ProcessAdamName);
                MOX_CHECK_RESULT(result)
                adam = result.value();
            }

            {
                const auto result = cSources[Source::AI::SWAMP::Name].source->requestFunction<Source::AI::SWAMP::TranslateType>(Source::AI::SWAMP::TranslateTypeName);
                MOX_CHECK_RESULT(result)
                translate = result.value();
            }

            {
                const auto result = cSources[Source::AI::SWAMP::Name].source->requestFunction<Source::AI::SWAMP::RequestAnnulment>(Source::AI::SWAMP::RequestAnnulmentName);
                MOX_CHECK_RESULT(result)
                annulment = result.value();
            }

            return {};
        }

    };

    MOX_DECLARE_PTR_STRUCTURE(SWAMPBackstep)
    MOX_REGISTRATE_NODE_CHILD(SWAMPBackstep)
}
}
