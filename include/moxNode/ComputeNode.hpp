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
            VkExtent3D dispatchExtent{1 , 1 , 1};
            FeatureFunctionType condition{};
            T push{};
            PushSourceType pushSource{};
        };

        MOX_NO_DISCARD static VkExtent3D groupsFor(const VkExtent2D extent , const std::uint32_t tile = 8u) noexcept
        {
            return VkExtent3D{(extent.width + tile - 1u) / tile , (extent.height + tile - 1u) / tile , 1u};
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

            vkCmdDispatch(cmd , inputData.dispatchExtent.width , inputData.dispatchExtent.height , inputData.dispatchExtent.depth);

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

            return {};
        }
    };

    using ComputeNode = ComputeNodeT<NoPush>;
    MOX_DECLARE_PTR_STRUCTURE(ComputeNode)
}
