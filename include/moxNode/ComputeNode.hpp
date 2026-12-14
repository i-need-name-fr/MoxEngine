#pragma once

#include <type_traits>
#include "NodePass.hpp"
#include "../moxSourceCluster/SceneBuffers.hpp"

namespace mox
{

    struct NoPush {};

    /*
        T is the struct of the push constant , it is the same struct as in the shader ( [[vk::push_constant]] ) :
            - ComputeNode                     the node WITHOUT a push constant ( T = NoPush )
            - ComputeNodeT<MyPush>            the node with a push constant
        the size of T is a multiple of 4 ( the Vulkan rule ) , the best one is a multiple of 16 ( the same layout as a float4 of the shader ) , and it is up to 128 bytes ( the minimum that every GPU has )

            struct MyPush { std::uint32_t mode; float scale; std::uint32_t pad0; std::uint32_t pad1; };   // 16 bytes
            ComputeNodeT<MyPush>::CreateInfo info{};
            info.push = MyPush{1u , 0.5f , 0u , 0u};                       // the value at the start
            info.pushSource = [this]{return MyPush{frameIndex , 0.5f , 0u , 0u};};   // or : the value is asked on EVERY execution ( it wins over info.push )
    */
    template<typename T = NoPush>
    class ComputeNodeT final : public NodePass
    {
    public:

        static constexpr bool HAS_PUSH = !std::is_same_v<T , NoPush>;

        static_assert(std::is_trivially_copyable_v<T> , "the push constant has to be trivially copyable ( it is copied into the command buffer )");
        static_assert(!HAS_PUSH || (sizeof(T) % 4u == 0u) , "the size of the push constant has to be a multiple of 4 ( better 16 ) : add the padding");
        static_assert(sizeof(T) <= 256 , "the push constant is bigger than 256 bytes : not every GPU has more");

        using FeatureFunctionType = std::function<bool(const GeneralFeatures&)>;
        using PushSourceType = std::function<T()>;

        SetTypicalOperators(ComputeNodeT)

        struct CreateInfo
        {
            moxContext2* context;
            std::string NodeName;
            std::string path_S;
            VkExtent3D dispatchExtent{1 , 1 , 1};   // the amount of THREADS ( not groups ) : the groups = dispatchExtent / [dispatch: X , Y , Z] of the .mox file , rounded up
            FeatureFunctionType condition{};
            T push{};
            PushSourceType pushSource{};
            Buffer::BufferBase2* indirect{nullptr};   // VkDispatchIndirectCommand : if set , the amount of groups is taken from it and dispatchExtent is not used
        };

        MOX_NO_DISCARD static VkExtent3D threadsFor(const VkExtent2D extent) noexcept
        {
            return VkExtent3D{extent.width , extent.height , 1u};
        }

        explicit ComputeNodeT(const CreateInfo& info) : NodePass(info.context , info.NodeName)
        {
            const std::filesystem::path fileMOX = info.path_S + ".mox";
            const auto result = initFile(fileMOX);
            if(!result.has_value())
            {
                engineLogger(result);
                processDelete();
                THROW_MESSAGE;
            }

            inputData = info;
            push = info.push;
            pushSource = info.pushSource;

            if(info.condition) condition = info.condition;
            else condition.reset();
        }

        void setPush(const T& value) noexcept requires (HAS_PUSH)
        {
            push = value;
        }

        MOX_NO_DISCARD virtual ErrorDataOutput<void> initPass() noexcept override
        {
            return _implCreatePipe();
        }

        virtual bool requestExecution() const noexcept override
        {
            if(condition.has_value())
            {
                const auto feat = features.value()();
                return condition.value()(feat);
            }
            return true;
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

            if constexpr (HAS_PUSH)
            {
                const T value = pushSource ? pushSource() : push;
                vkCmdPushConstants(cmd , pipe->layout->layout , VK_SHADER_STAGE_COMPUTE_BIT , 0 , sizeof(T) , &value);
            }

            if(inputData.indirect)
            {
                auto barrier = inputData.indirect->translateBuffer(VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT , VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT);
                const auto dependency = TypicalDependency<1>(&barrier);
                vkCmdPipelineBarrier2(cmd , &dependency);
                vkCmdDispatchIndirect(cmd , inputData.indirect->buffer , 0);
            }
            else
            {
                vkCmdDispatch(cmd , dispatch.width , dispatch.height , dispatch.depth);
            }

            shaders[0] = nullptr;

            cmdBindShadersEXT(cmd , 1 , stage , shaders);

            return {};
        }

        ~ComputeNodeT() noexcept
        {
            processDelete();
        }

    private:

        pShaderPipe2 pipe{};
        std::optional<FeatureFunctionType> condition;
        std::optional<Source::SceneBuffers::RequestFeaturesFunctionType> features{};
        CreateInfo inputData{};
        T push{};
        PushSourceType pushSource{};

        VkExtent3D dispatch{1 ,1 , 1};

        void processDelete() noexcept override
        {
            pipe = nullptr;
            inputData = {};
            condition.reset();
            features.reset();
            pushSource = {};
            NodePass::processDelete();
        }

        MOX_NO_DISCARD ErrorDataOutput<void> _implCreatePipe() noexcept
        {
            try
            {
                std::vector<VkPushConstantRange> pushes{};

                if constexpr (HAS_PUSH)
                {
                    VkPushConstantRange range{};
                    range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
                    range.offset = 0;
                    range.size = static_cast<std::uint32_t>(sizeof(T));
                    pushes.push_back(range);
                }

                pipe = std::make_shared<ShaderPipe2>(context);
                const auto result = processPipe(pipe.get() , VK_SHADER_STAGE_COMPUTE_BIT , pushes);
                MOX_CHECK_RESULT(result)

                {
                    ShaderObject2::CreateInfo info{};
                    info.context = context;
                    info.currentStage = VK_SHADER_STAGE_COMPUTE_BIT;
                    info.nextStage = 0;
                    info.filePath = inputData.path_S + ".hlsl";
                    info.layouts = pipe->getLayouts();
                    info.pushes = pushes;

                    pipe->addShader(info);
                }
            }
            catch(std::exception &e)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to create ComputeNode named -> {}", inputData.NodeName));
            }

            if(condition.has_value())
            {
                const auto it = cSources.find(Source::SceneBuffers::Name);
                if(it == cSources.end())
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to perform condition for ComputeNode , since the SceneBuffers are not requested , Node name -> {}" , inputData.NodeName));
                }

                const auto result = it->second.source->template requestFunction<Source::SceneBuffers::RequestFeaturesFunctionType>(Source::SceneBuffers::RequestFeaturesFunctionName);
                MOX_CHECK_RESULT(result)

                features = result.value();
            }
            if(!isDispatchDeclared())
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("the .mox file of ComputeNode has no [dispatch: X , Y , Z] line ( the size of the work group ) , Node name -> {}" , inputData.NodeName));
            }

            // dispatchExtent is the amount of THREADS , the size of a group is in the .mox file
            const VkExtent3D ex = getDispatchSize();
            const std::uint32_t x = (inputData.dispatchExtent.width + ex.width - 1u) / ex.width;
            const std::uint32_t y = (inputData.dispatchExtent.height + ex.height - 1u) / ex.height;
            const std::uint32_t z = (inputData.dispatchExtent.depth + ex.depth - 1u) / ex.depth;
            dispatch = {x , y , z};
            return {};
        }
    };

    using ComputeNode = ComputeNodeT<NoPush>;
    MOX_DECLARE_PTR_STRUCTURE(ComputeNode)
}
