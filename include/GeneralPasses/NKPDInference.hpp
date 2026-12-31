#pragma once
#include "../NodeFamily/NodeChild.hpp"
#include "NKPDPassCommon.hpp"

namespace mox
{
namespace Passes
{

    // the inference of NKPD : one compute shader , one dispatch , the push constant of the step ( NKPDPassPush )
    class NKPDInference : public utils::NodeChild
    {
    public:

        using utils::NodeChild::NodeChild;

        MOX_NO_DISCARD virtual ErrorDataOutput<void> initPass() noexcept override
        {
            try
            {
                VkPushConstantRange range{};
                range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
                range.offset = 0;
                range.size = sizeof(NKPDPassPush);

                pipe = std::make_shared<ShaderPipe2>(context);
                {
                    const auto result = processPipe(pipe.get() , VK_SHADER_STAGE_COMPUTE_BIT , {range});
                    MOX_CHECK_RESULT(result)
                }
                {
                    const auto result = NodeSetupData(pipe.get());
                    MOX_CHECK_RESULT(result)
                }

                const auto path = NodeGetShaderPath();
                MOX_CHECK_RESULT(path)

                ShaderObject2::CreateInfo info{};
                info.context = context;
                info.currentStage = VK_SHADER_STAGE_COMPUTE_BIT;
                info.nextStage = 0;
                info.filePath = path.value().string();
                info.layouts = pipe->getLayouts();
                info.pushes = {range};
                pipe->addShader(info);
            }
            catch(std::exception &e)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to create the inference of NKPD , node -> {}" , getPassName()));
            }

            return {};
        }

        virtual ErrorDataOutput<void> executePass(VkCommandBuffer &cmd) noexcept override
        {
            bindAutoDescriptorBuffers(cmd , VK_PIPELINE_BIND_POINT_COMPUTE , pipe->layout.get());
            const auto result = bindBarrier(cmd);
            MOX_CHECK_RESULT(result)

            VkShaderEXT shaders[1] = {pipe->shaders[0]->shader};
            VkShaderStageFlagBits stage[1] = {VK_SHADER_STAGE_COMPUTE_BIT};
            cmdBindShadersEXT(cmd , 1 , stage , shaders);

            const NKPDPassPush push{NKPD_PASS_STEPS[0] , 1u};
            vkCmdPushConstants(cmd , pipe->layout->layout , VK_SHADER_STAGE_COMPUTE_BIT , 0 , sizeof(push) , &push);

            const VkExtent3D groups = NodeGetDispatch();
            vkCmdDispatch(cmd , groups.width , groups.height , groups.depth);

            shaders[0] = nullptr;
            cmdBindShadersEXT(cmd , 1 , stage , shaders);

            return {};
        }

    private:

        pShaderPipe2 pipe{};
    };

    class NKPDInferenceDiffuse final : public NKPDInference
    {
    public:
        inline static const std::string Name = "NKPDInference_Diffuse";
        using NKPDInference::NKPDInference;
    };
    MOX_REGISTRATE_NODE_CHILD(NKPDInferenceDiffuse)

    class NKPDInferenceIndirect final : public NKPDInference
    {
    public:
        inline static const std::string Name = "NKPDInference_Indirect";
        using NKPDInference::NKPDInference;
    };
    MOX_REGISTRATE_NODE_CHILD(NKPDInferenceIndirect)

}
}
