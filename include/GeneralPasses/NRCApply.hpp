#pragma once
#include "../NodeFamily/NodeChild.hpp"

#include "../moxNode/NodePass.hpp"
#include "../moxSourceCluster/SceneImages.hpp"
#include "../moxSourceCluster/SceneBuffers.hpp"
#include "../AI/NRC/NRC.hpp"

namespace mox
{
namespace Passes
{
    // the optimizer of NRC : ONE pass ( it was NRCApply1 , 2 and 3 ) . Adam of both layers of the MLP is NeuralBuffer::adamStep ( processAdam.hlsl , it makes its own barriers ) ,
    // the hash grid has its own shader ( applyHash.hlsl ) . then the weights go back to the optimal layout and the gradients are cleared
    class NRCApply : public utils::NodeChild
    {
    public:

        struct CreateInfo
        {
            std::string path_S;
            moxContext2* _Nonnull context;
        };

        SetTypicalOperators(NRCApply)

        inline static const std::string Name = "NRCApply";

        explicit NRCApply(moxContext2* context , const MDL::MDLNode& node) : utils::NodeChild(context , node)
        {
            _implSetupInput(context , node);
        }

        explicit NRCApply(moxContext2* context , const MDL::MDLNode& node , ConditionFunction&& function) : utils::NodeChild(context , node , std::move(function))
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
            return features.NRC;
        }

        virtual ErrorDataOutput<void> executePass(VkCommandBuffer &cmd) noexcept override
        {
            bindAutoDescriptorBuffers(cmd , VK_PIPELINE_BIND_POINT_COMPUTE , pipe->layout.get());
            const auto result = bindBarrier(cmd);
            MOX_CHECK_RESULT(result)

            // the layers of the MLP
            adam(cmd);

            // the hash grid
            const uint32_t x = 4194304 / 128;

            VkShaderEXT shaders[1] = {pipe->shaders[0]->shader};
            VkShaderStageFlagBits stage[1] = {VK_SHADER_STAGE_COMPUTE_BIT};

            cmdBindShadersEXT(cmd , 1 , stage , shaders);

            vkCmdDispatch(cmd , x , MOX_NRC_MAX_HASH_GRID_SIZE , 1);

            shaders[0] = nullptr;

            cmdBindShadersEXT(cmd , 1 , stage , shaders);
            translate(cmd , Source::AI::NeuralRadianceCache::TranslateType::ToOptimal);
            annulment(cmd);
            return {};
        }

        ~NRCApply() noexcept
        {
            processDelete();
        }

    private:

        pShaderPipe2 pipe{nullptr};
        CreateInfo inputData{};
        Source::SceneBuffers::RequestFeaturesFunctionType requestFeatures{};
        Source::AI::NeuralRadianceCache::requestAnnulment annulment{};
        Source::AI::NeuralRadianceCache::requestTranslate translate{};
        Source::AI::NeuralRadianceCache::requestAdam adam{};

        void processDelete() noexcept override
        {
            pipe = nullptr;
            inputData = {};
            requestFeatures = {};
            translate = {};
            annulment = {};
            adam = {};
            NodePass::processDelete();
        }

        void processCopy(NRCApply&& input) noexcept
        {
            pipe = std::move(input.pipe);
            inputData = input.inputData;
            requestFeatures = std::move(input.requestFeatures);
        }

        MOX_NO_DISCARD ErrorDataOutput<void> _implCreatePipe() noexcept
        {
            moxContext2* context = inputData.context;

            try
            {
                pipe = std::make_shared<ShaderPipe2>(inputData.context);
                const auto result = processPipe(pipe.get() , VK_SHADER_STAGE_COMPUTE_BIT);
                MOX_CHECK_RESULT(result)

                {
                    ShaderObject2::CreateInfo info{};
                    info.context = context;
                    info.currentStage = VK_SHADER_STAGE_COMPUTE_BIT;
                    info.nextStage = 0;
                    info.filePath = inputData.path_S + ".hlsl";
                    info.layouts = pipe->getLayouts();
                    info.pushes=  {};

                    pipe->addShader(info);
                }
            }
            catch(std::exception &e)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , "failed to create Pipe or shader for NRCApply pass , please check the ,logs above");
            }

            {
                const auto result = cSources[Source::SceneBuffers::Name].source->requestFunction<Source::SceneBuffers::RequestFeaturesFunctionType>(Source::SceneBuffers::RequestFeaturesFunctionName);
                MOX_CHECK_RESULT(result)

                requestFeatures = result.value();
            }

            {
                const auto result = cSources[Source::AI::NeuralRadianceCache::Name].source->requestFunction<Source::AI::NeuralRadianceCache::requestAnnulment>(Source::AI::NeuralRadianceCache::requestAnnulmentName);
                MOX_CHECK_RESULT(result)

                annulment = result.value();
            }

            {
                const auto result = cSources[Source::AI::NeuralRadianceCache::Name].source->requestFunction<Source::AI::NeuralRadianceCache::requestTranslate>(Source::AI::NeuralRadianceCache::requestTranslateName);
                MOX_CHECK_RESULT(result)

                translate = result.value();
            }

            {
                const auto result = cSources[Source::AI::NeuralRadianceCache::Name].source->requestFunction<Source::AI::NeuralRadianceCache::requestAdam>(Source::AI::NeuralRadianceCache::requestAdamName);
                MOX_CHECK_RESULT(result)

                adam = result.value();
            }

            return {};
        }
    };

    MOX_DECLARE_PTR_STRUCTURE(NRCApply)
    MOX_REGISTRATE_NODE_CHILD(NRCApply)
}
}
