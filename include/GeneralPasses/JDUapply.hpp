#pragma once
#include "../NodeFamily/NodeChild.hpp"

#include "../moxNode/NodePass.hpp"
#include "../moxSourceCluster/IndirectExtent.hpp"
#include "../moxSourceCluster/SceneImages.hpp"
#include "../moxSourceCluster/SceneBuffers.hpp"
#include "../AI/JDU/JDU.hpp"

namespace mox
{
namespace Passes
{
    class JDUApply : public utils::NodeChild
    {
    public:

        struct CreateInfo
        {
            std::string path_S;
            moxContext2* _Nonnull context;
        };

        SetTypicalOperators(JDUApply)

        inline static const std::string Name = "JDUApply";

        explicit JDUApply(moxContext2* context , const MDL::MDLNode& node) : utils::NodeChild(context , node)
        {
            _implSetupInput(context , node);
        }

        explicit JDUApply(moxContext2* context , const MDL::MDLNode& node , ConditionFunction&& function) : utils::NodeChild(context , node , std::move(function))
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
            return MOX_JDU_TRAINING_REQUIRED != 0;
        }

        virtual ErrorDataOutput<void> executePass(VkCommandBuffer &cmd) noexcept override
        {
            adam(cmd);
            translate(cmd , Source::AI::JDU::TranslateType::ToOptimal);
            annulment(cmd);
            return {};
        }

        ~JDUApply() noexcept
        {
            processDelete();
        }

    private:

        CreateInfo inputData{};
        Source::AI::JDU::requestTranslate translate{};
        Source::AI::JDU::requestAnnulment annulment{};
        Source::AI::JDU::requestAdam adam{};
        
        void processDelete() noexcept override
        {
            inputData = {};
            NodePass::processDelete();
        }

        void processCopy(JDUApply&& input) noexcept
        {
            inputData = input.inputData;
        }

        MOX_NO_DISCARD ErrorDataOutput<void> _implCreatePipe() noexcept
        {
            moxContext2* context = inputData.context;

            {
                const auto result = cSources[Source::AI::JDU::Name].source->requestFunction<Source::AI::JDU::requestTranslate>(Source::AI::JDU::requestTranslateName);
                MOX_CHECK_RESULT(result)

                translate = result.value();
            }

            {
                const auto result = cSources[Source::AI::JDU::Name].source->requestFunction<Source::AI::JDU::requestAnnulment>(Source::AI::JDU::requestAnnulmentName);
                MOX_CHECK_RESULT(result)

                annulment = result.value();
            }

            {
                const auto result = cSources[Source::AI::JDU::Name].source->requestFunction<Source::AI::JDU::requestAdam>(Source::AI::JDU::requestAdamName);
                MOX_CHECK_RESULT(result)

                adam = result.value();
            }

            return {};
        }       
    };

    MOX_DECLARE_PTR_STRUCTURE(JDUApply)
    MOX_REGISTRATE_NODE_CHILD(JDUApply)
}
}