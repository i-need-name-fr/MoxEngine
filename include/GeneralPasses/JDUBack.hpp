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
    // the backward pass of JDU ( Shaders/JDU/backstepShader ) : the gradients of the 3 layers . it works only when the training is compiled in ( MOX_JDU_TRAINING_REQUIRED )
    class JDUBack : public utils::NodeChild
    {
    public:

        struct CreateInfo
        {
            std::string path_S;
            moxContext2* _Nonnull context;
        };

        SetTypicalOperators(JDUBack)

        inline static const std::string Name = "JDUBack";

        explicit JDUBack(moxContext2* context , const MDL::MDLNode& node) : utils::NodeChild(context , node)
        {
            _implSetupInput(context , node);
        }

        explicit JDUBack(moxContext2* context , const MDL::MDLNode& node , ConditionFunction&& function) : utils::NodeChild(context , node , std::move(function))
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
            bindAutoDescriptorBuffers(cmd , VK_PIPELINE_BIND_POINT_COMPUTE , pipe->layout.get());
            const auto result = bindBarrier(cmd);
            MOX_CHECK_RESULT(result)

            // now the shaders
            VkShaderEXT shaders[1] = {pipe->shaders[0]->shader};
            VkShaderStageFlagBits stage[1] = {VK_SHADER_STAGE_COMPUTE_BIT};

            cmdBindShadersEXT(cmd , 1 , stage , shaders);

            // the centre of the net is a pixel of the FULL resolution : the tiles are the tiles of it
            const VkExtent2D gridExtent = inputData.context->getResolutionExtent();
            const std::uint32_t tilesX = (gridExtent.width + MOX_NKPD_RESOLUTION_DIVISOR - 1u) / MOX_NKPD_RESOLUTION_DIVISOR;
            const std::uint32_t tilesY = (gridExtent.height + MOX_NKPD_RESOLUTION_DIVISOR - 1u) / MOX_NKPD_RESOLUTION_DIVISOR;
            vkCmdDispatch(cmd , (tilesX + 7) / 8 , (tilesY + 7) / 8 , 1);

            shaders[0] = nullptr;

            cmdBindShadersEXT(cmd , 1 , stage , shaders);

            translate(cmd , Source::AI::JDU::TranslateType::ToRowMajor);
            return {};
        }

        ~JDUBack() noexcept
        {
            processDelete();
        }

    private:

        pShaderPipe2 pipe{nullptr};
        CreateInfo inputData{};
        Source::AI::JDU::requestTranslate translate{};

        void processDelete() noexcept override
        {
            pipe = nullptr;
            inputData = {};
            translate = {};
            NodePass::processDelete();
        }

        void processCopy(JDUBack&& input) noexcept
        {
            pipe = std::move(input.pipe);
            inputData = input.inputData;
            translate = std::move(input.translate);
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
                    info.pushes = {};

                    pipe->addShader(info);
                }
            }
            catch(std::exception &e)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , "failed to create Pipe or shader for JDUBack pass , please check the ,logs above");
            }

            {
                const auto result = cSources[Source::AI::JDU::Name].source->requestFunction<Source::AI::JDU::requestTranslate>(Source::AI::JDU::requestTranslateName);
                MOX_CHECK_RESULT(result)

                translate = result.value();
            }

            return {};
        }
    };

    MOX_DECLARE_PTR_STRUCTURE(JDUBack)
    MOX_REGISTRATE_NODE_CHILD(JDUBack)
}
}
