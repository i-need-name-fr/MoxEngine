#pragma once
#include "../NodeFamily/NodeChild.hpp"

#include "../moxNode/NodePass.hpp"
#include "../AI/JDU/JDU.hpp"

namespace mox
{
namespace Passes
{
    // a new step of the training of JDU ( Shaders/JDU/trainingShader ) : the counter of Adam grows , the count of the valid samples starts again . before the backward pass of the frame
    class JDUTrain : public utils::NodeChild
    {
    public:

        struct CreateInfo
        {
            std::string path_S;
            moxContext2* _Nonnull context;
        };

        SetTypicalOperators(JDUTrain)

        inline static const std::string Name = "JDUTrain";

        explicit JDUTrain(moxContext2* context , const MDL::MDLNode& node) : utils::NodeChild(context , node)
        {
            _implSetupInput(context , node);
        }

        explicit JDUTrain(moxContext2* context , const MDL::MDLNode& node , ConditionFunction&& function) : utils::NodeChild(context , node , std::move(function))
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

            VkShaderEXT shaders[1] = {pipe->shaders[0]->shader};
            VkShaderStageFlagBits stage[1] = {VK_SHADER_STAGE_COMPUTE_BIT};

            cmdBindShadersEXT(cmd , 1 , stage , shaders);

            vkCmdDispatch(cmd , 1 , 1 , 1);

            shaders[0] = nullptr;

            cmdBindShadersEXT(cmd , 1 , stage , shaders);

            return {};
        }

        ~JDUTrain() noexcept
        {
            processDelete();
        }

    private:

        pShaderPipe2 pipe{nullptr};
        CreateInfo inputData{};

        void processDelete() noexcept override
        {
            pipe = nullptr;
            inputData = {};
            NodePass::processDelete();
        }

        void processCopy(JDUTrain&& input) noexcept
        {
            pipe = std::move(input.pipe);
            inputData = input.inputData;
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
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , "failed to create Pipe or shader for JDUTrain pass , please check the ,logs above");
            }

            return {};
        }
    };

    MOX_DECLARE_PTR_STRUCTURE(JDUTrain)
    MOX_REGISTRATE_NODE_CHILD(JDUTrain)
}
}
