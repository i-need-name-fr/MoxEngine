#pragma once
#include "../NodeFamily/NodeChild.hpp"

#include "../moxNode/NodePass.hpp"
#include "../moxSourceCluster/SceneImages.hpp"
#include "../moxSourceCluster/SceneBuffers.hpp"
#include "../AI/NKPD/NKPD.hpp"

namespace mox
{
namespace Passes
{
    // the optimizer of NKPD : ONE pass for all the layers of both nets ( it was NKPDApply1 , 2 and 3 : a layer each ) . there is no shader here : Adam of every layer
    // is NeuralBuffer::adamStep ( processAdam.hlsl ) , it makes its own barriers . then the weights go back to the optimal layout and the gradients are cleared
    class NKPDApply : public utils::NodeChild
    {
    public:

        struct CreateInfo
        {
            std::string path_S;
            moxContext2* _Nonnull context;
        };

        SetTypicalOperators(NKPDApply)

        inline static const std::string Name = "NKPDApply";

        explicit NKPDApply(moxContext2* context , const MDL::MDLNode& node) : utils::NodeChild(context , node)
        {
            _implSetupInput(context , node);
        }

        explicit NKPDApply(moxContext2* context , const MDL::MDLNode& node , ConditionFunction&& function) : utils::NodeChild(context , node , std::move(function))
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
            return features.NKPDTrain;
        }

        virtual ErrorDataOutput<void> executePass(VkCommandBuffer &cmd) noexcept override
        {
            bindAutoDescriptorBuffers(cmd , VK_PIPELINE_BIND_POINT_COMPUTE , pipe->layout.get());
            const auto result = bindBarrier(cmd);
            MOX_CHECK_RESULT(result)

            adam(cmd);
            translate(cmd , Source::AI::NKPD::TranslateType::ToOptimal);
            annulment(cmd);
            return {};
        }

        ~NKPDApply() noexcept
        {
            processDelete();
        }

    private:

        pShaderPipe2 pipe{nullptr};
        CreateInfo inputData{};
        Source::SceneBuffers::RequestFeaturesFunctionType requestFeatures{};
        Source::AI::NKPD::requestTranslate translate{};
        Source::AI::NKPD::requestAnnulment annulment{};
        Source::AI::NKPD::requestAdam adam{};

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

        void processCopy(NKPDApply&& input) noexcept
        {
            pipe = std::move(input.pipe);
            inputData = input.inputData;
            requestFeatures = std::move(input.requestFeatures);
        }

        MOX_NO_DISCARD ErrorDataOutput<void> _implCreatePipe() noexcept
        {
            try
            {
                pipe = std::make_shared<ShaderPipe2>(inputData.context);
                const auto result = processPipe(pipe.get() , VK_SHADER_STAGE_COMPUTE_BIT);
                MOX_CHECK_RESULT(result)
            }
            catch(std::exception &e)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , "failed to create Pipe for NKPDApply pass , please check the ,logs above");
            }

            {
                const auto result = cSources[Source::SceneBuffers::Name].source->requestFunction<Source::SceneBuffers::RequestFeaturesFunctionType>(Source::SceneBuffers::RequestFeaturesFunctionName);
                MOX_CHECK_RESULT(result)

                requestFeatures = result.value();
            }

            {
                const auto result = cSources[Source::AI::NKPD::Name].source->requestFunction<Source::AI::NKPD::requestTranslate>(Source::AI::NKPD::requestTranslateName);
                MOX_CHECK_RESULT(result)

                translate = result.value();
            }

            {
                const auto result = cSources[Source::AI::NKPD::Name].source->requestFunction<Source::AI::NKPD::requestAnnulment>(Source::AI::NKPD::requestAnnulmentName);
                MOX_CHECK_RESULT(result)

                annulment = result.value();
            }

            {
                const auto result = cSources[Source::AI::NKPD::Name].source->requestFunction<Source::AI::NKPD::requestAdam>(Source::AI::NKPD::requestAdamName);
                MOX_CHECK_RESULT(result)

                adam = result.value();
            }

            return {};
        }
    };

    MOX_DECLARE_PTR_STRUCTURE(NKPDApply)
    MOX_REGISTRATE_NODE_CHILD(NKPDApply)
}
}
