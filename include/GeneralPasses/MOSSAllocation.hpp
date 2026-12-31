#pragma once
#include "../NodeFamily/NodeChild.hpp"

#include "../moxNode/NodePass.hpp"
#include "../moxSourceCluster/SceneImages.hpp"
#include "../moxSourceCluster/SceneBuffers.hpp"
#include "../moxSourceCluster/MOSS.hpp"


namespace mox
{
namespace Passes
{
    class MOSSAllocation : public utils::NodeChild
    {

    public:

        SetTypicalOperators(MOSSAllocation)
        
        struct CreateInfo
        {
            std::string path_S;
            moxContext2* _Nonnull context;
        };

        inline static const std::string Name = "MOSSAllocationConditional";

        explicit MOSSAllocation(moxContext2* context , const MDL::MDLNode& node) : utils::NodeChild(context , node)
        {
            _implSetupInput(context , node);
        }

        explicit MOSSAllocation(moxContext2* context , const MDL::MDLNode& node , ConditionFunction&& function) : utils::NodeChild(context , node , std::move(function))
        {
            _implSetupInput(context , node);
        }

        void _implSetupInput(moxContext2* context , [[maybe_unused]] const MDL::MDLNode& node)
        {
            inputData.context = context;
            inputData.path_S = NodeShaderStem();
        }

        virtual ErrorDataOutput<void> initPass() noexcept override
        {
            return _implCreatePipe();
        }

        virtual bool requestExecution() const noexcept override
        {
            const auto features = requestFeatures();
            return features.MOSS || features.MOSSRSP;
        }

        virtual ErrorDataOutput<void> executePass(VkCommandBuffer& cmd) noexcept override
        {

            // BeginCmd(cmd);

            bindAutoDescriptorBuffers(cmd , VK_PIPELINE_BIND_POINT_COMPUTE , pipe->layout.get());
            const auto result = bindBarrier(cmd);
            MOX_CHECK_RESULT(result)

            // now the shaders
            VkShaderEXT shaders[1] = {pipe->shaders[0]->shader};
            VkShaderStageFlagBits stage[1] = {VK_SHADER_STAGE_COMPUTE_BIT};

            cmdBindShadersEXT(cmd , 1 , stage , shaders);


            vkCmdDispatch(cmd , x , 1 , 1);


            shaders[0] = nullptr;

            cmdBindShadersEXT(cmd , 1 , stage , shaders);
            // EndCmd(cmd);

            return {};
        }

        ~MOSSAllocation() noexcept
        {
            processDelete();
        }

    private:

        void processDelete() noexcept override
        {
            pipe = nullptr;
            inputData = {};
            NodePass::processDelete();
        }

        pShaderPipe2 pipe{nullptr};
        CreateInfo inputData{};

        uint32_t probeCount = 0;
        uint32_t x = 0;

        Source::SceneBuffers::RequestFeaturesFunctionType requestFeatures{};
        Source::MOSS::FunctionType BeginCmd{};
        Source::MOSS::FunctionType EndCmd{};
        Source::MOSS::FunctionGeneralInfo MOSSGetGeneralInfo{};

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

                {
                    const auto result = cSources[Source::MOSS::Name].source->requestFunction<Source::MOSS::FunctionType>(Source::MOSS::BeginFunctionName);
                    MOX_CHECK_RESULT(result)
                    BeginCmd = result.value();
                }

                {
                    const auto result = cSources[Source::MOSS::Name].source->requestFunction<Source::MOSS::FunctionType>(Source::MOSS::EndFunctionName);
                    MOX_CHECK_RESULT(result)
                    EndCmd = result.value();
                }

                {
                    const auto result = cSources[Source::MOSS::Name].source->requestFunction<Source::MOSS::FunctionGeneralInfo>(Source::MOSS::GetGeneralInfoFunctionName);
                    MOX_CHECK_RESULT(result)
                    MOSSGetGeneralInfo = result.value();
                }

                {
                    const auto result = cSources[Source::SceneBuffers::Name].source->requestFunction<Source::SceneBuffers::RequestFeaturesFunctionType>(Source::SceneBuffers::RequestFeaturesFunctionName);
                    MOX_CHECK_RESULT(result);
                    requestFeatures = result.value();
                }

            }
            catch(std::exception &e)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , "failed to create Pipe or shader for MOSS Allocation pass , please check the logs above");
            }

            const auto info = MOSSGetGeneralInfo();
            probeCount = info.totalProbeCount;
            const auto dispatch = this->getDispatchSize();

            const uint32_t dX = dispatch.width;
            x = (probeCount - 1 + dX) / dX;

            return {};
        }

    };

    MOX_DECLARE_PTR_STRUCTURE(MOSSAllocation)
    MOX_REGISTRATE_NODE_CHILD(MOSSAllocation)
}
}