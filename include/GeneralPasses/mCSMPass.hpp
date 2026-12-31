#pragma once
#include "../NodeFamily/NodeChild.hpp"

// the test : the cascades are saved as pictures when the program closes ( see saveCascades ) . 0 : off
#ifndef MOX_CSM_DUMP_ON_EXIT
#define MOX_CSM_DUMP_ON_EXIT 1
#endif

#ifndef STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#endif
#include <stb/stb_image_write.h>
#include <algorithm>
#include <filesystem>
#include <limits>

#include "../moxNode/NodePass.hpp"
#include "../moxObject/VertexHeap.hpp"
#include "../moxSourceCluster/CascadeShadow.hpp"
#include "../moxSourceCluster/SceneBuffers.hpp"

namespace mox
{
namespace Passes
{
    /*
    */
    class mCSMPass : public utils::NodeChild
    {
    public:

        SetTypicalOperators(mCSMPass)

        struct CreateInfo
        {
            moxContext2* context{};
            std::string path_S;   // the directory with csm.mox , cullPass.hlsl , taskShader.hlsl , meshShader.hlsl , fragmentShader.hlsl
        };

        inline static const std::string Name = "mCSMPass";

        explicit mCSMPass(moxContext2* context , const MDL::MDLNode& node) : utils::NodeChild(context , node)
        {
            _implSetupInput(context , node);
        }

        explicit mCSMPass(moxContext2* context , const MDL::MDLNode& node , ConditionFunction&& function) : utils::NodeChild(context , node , std::move(function))
        {
            _implSetupInput(context , node);
        }

        void _implSetupInput(moxContext2* context , [[maybe_unused]] const MDL::MDLNode& node)
        {
            inputData.context = context;
            inputData.path_S = std::filesystem::path(NodeShaderStem()).parent_path().generic_string() + "/";
        }

        MOX_NO_DISCARD virtual ErrorDataOutput<void> initPass() noexcept override
        {
            return _implCreatePipe();
        }

        // the shadow maps are drawn only if the feature CSM is on ( the same flag as the condition of the node that makes the matrices )
        virtual bool requestExecution() const noexcept override
        {
            if(!requestFeatures) return true;
            return requestFeatures().CSM != 0;
        }

        virtual ErrorDataOutput<void> executePass(VkCommandBuffer &cmd) noexcept override
        {
            const std::uint32_t size = Source::VertexHeap::getInstanceLayoutSize();
            if(size == 0 || !Source::VertexHeap::indirectBuffer || !Source::VertexHeap::slotsBuffer) return {};

            bindAutoDescriptorBuffers(cmd , VK_PIPELINE_BIND_POINT_COMPUTE , pipe->layout.get());
            bindAutoDescriptorBuffers(cmd , VK_PIPELINE_BIND_POINT_GRAPHICS , pipe->layout.get());

            // the matrices are written by CSMMatrix ( compute ) , they are read by the culling and by the mesh shader
            {
                auto barrier = cascadeInfos->translateBuffer(VK_ACCESS_2_SHADER_STORAGE_READ_BIT , VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT);
                const auto dep = TypicalDependency<1>(&barrier);
                vkCmdPipelineBarrier2(cmd , &dep);
            }

            {
                auto barrier = cascadePool->translate(VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT , VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT);
                const auto dep = TypicalDependency<1>(&barrier);
                vkCmdPipelineBarrier2(cmd , &dep);
            }

            VkRect2D scissor{};
            scissor.offset = {0 , 0};
            scissor.extent = {MOX_CSM_RESOLUTION , MOX_CSM_RESOLUTION};

            VkViewport viewport{};
            viewport.x = 0.0f;
            viewport.y = 0.0f;
            viewport.width = static_cast<float>(MOX_CSM_RESOLUTION);
            viewport.height = static_cast<float>(MOX_CSM_RESOLUTION);
            viewport.minDepth = 0.0f;
            viewport.maxDepth = 1.0f;

            const VkShaderStageFlagBits computeStage[1] = {VK_SHADER_STAGE_COMPUTE_BIT};
            const VkShaderStageFlagBits graphicsStages[4] = {VK_SHADER_STAGE_VERTEX_BIT , VK_SHADER_STAGE_TASK_BIT_EXT , VK_SHADER_STAGE_MESH_BIT_EXT , VK_SHADER_STAGE_FRAGMENT_BIT};

            for(std::uint32_t cascade = 0 ; cascade < MOX_CSM_MAX_CASCADE ; cascade++)
            {
                // 1. the culling against the cascade
                Source::VertexHeap::annulmentIndirect(cmd);

                {
                    auto barrier = Source::VertexHeap::slotsBuffer->translateBuffer(VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT , VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
                    const auto dep = TypicalDependency<1>(&barrier);
                    vkCmdPipelineBarrier2(cmd , &dep);
                }

                const std::uint32_t push[4] = {cascade , size , Source::VertexHeap::getSlotsCapacity() , size};
                vkCmdPushConstants(cmd , pipe->layout->layout , PUSH_STAGES , 0 , sizeof(push) , push);

                {
                    const VkShaderEXT shaders[1] = {pipe->shaders[0]->shader};
                    cmdBindShadersEXT(cmd , 1 , computeStage , shaders);
                }
                vkCmdDispatch(cmd , size , 1 , 1);
                {
                    const VkShaderEXT shaders[1] = {VK_NULL_HANDLE};
                    cmdBindShadersEXT(cmd , 1 , computeStage , shaders);
                }

                {
                    std::array<VkBufferMemoryBarrier2 , 2> barriers{};
                    barriers[0] = Source::VertexHeap::indirectBuffer->translateBuffer(VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT , VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT);
                    barriers[1] = Source::VertexHeap::slotsBuffer->translateBuffer(VK_ACCESS_2_SHADER_STORAGE_READ_BIT , VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT);
                    const auto dep = TypicalDependency<2>(barriers.data());
                    vkCmdPipelineBarrier2(cmd , &dep);
                }

                // 2. the draw into the layer of the cascade
                {
                    const VkShaderEXT shaders[4] = {VK_NULL_HANDLE , pipe->shaders[1]->shader , pipe->shaders[2]->shader , pipe->shaders[3]->shader};
                    cmdBindShadersEXT(cmd , 4 , graphicsStages , shaders);
                }

                vkCmdSetCullMode(cmd , VK_CULL_MODE_NONE);   // the surfaces are not always closed ( leaves , planes ) : the bias is for the acne
                vkCmdSetFrontFace(cmd , VK_FRONT_FACE_COUNTER_CLOCKWISE);
                vkCmdSetDepthTestEnable(cmd , VK_TRUE);
                vkCmdSetDepthWriteEnable(cmd , VK_TRUE);
                vkCmdSetDepthCompareOp(cmd , VK_COMPARE_OP_LESS);
                vkCmdSetViewportWithCount(cmd , 1 , &viewport);
                vkCmdSetScissorWithCount(cmd , 1 , &scissor);
                vkCmdSetRasterizerDiscardEnable(cmd , VK_FALSE);
                vkCmdSetDepthBiasEnable(cmd , VK_TRUE);
                vkCmdSetDepthBias(cmd , DEPTH_BIAS_CONSTANT , 0.0f , DEPTH_BIAS_SLOPE);
                vkCmdSetStencilTestEnable(cmd , VK_FALSE);
                cmdSetPolygonModeEXT(cmd , VK_POLYGON_MODE_FILL);
                cmdSetRasterizationSamplesEXT(cmd , VK_SAMPLE_COUNT_1_BIT);
                const VkSampleMask sampleMask = 0xFFFFFFFF;
                cmdSetSampleMaskEXT(cmd , VK_SAMPLE_COUNT_1_BIT , &sampleMask);
                cmdSetAlphaToCoverageEnableEXT(cmd , VK_FALSE);

                const VkExtent2D shadingRate = {1 , 1};
                const VkFragmentShadingRateCombinerOpKHR combiners[2] = {VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR , VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR};
                cmdSetFragmentShadingRateKHR(cmd , &shadingRate , combiners);

                vkCmdPushConstants(cmd , pipe->layout->layout , PUSH_STAGES , 0 , sizeof(push) , push);

                VkRenderingAttachmentInfo depthAtt{};
                depthAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                depthAtt.imageView = cascadePool->ViewAt(cascade);
                depthAtt.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                depthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                depthAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                depthAtt.clearValue.depthStencil = {1.0f , 0};
                depthAtt.resolveMode = VK_RESOLVE_MODE_NONE;

                VkRenderingInfo info{};
                info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
                info.renderArea.offset = {0 , 0};
                info.renderArea.extent = {MOX_CSM_RESOLUTION , MOX_CSM_RESOLUTION};
                info.layerCount = 1;
                info.colorAttachmentCount = 0;
                info.pColorAttachments = nullptr;
                info.pDepthAttachment = &depthAtt;

                vkCmdBeginRendering(cmd , &info);
                cmdDrawMeshTasksIndirectEXT(cmd , Source::VertexHeap::indirectBuffer->buffer , 0 , 1 , sizeof(VkDrawMeshTasksIndirectCommandEXT));
                vkCmdEndRendering(cmd);

                {
                    const VkShaderEXT shaders[4] = {VK_NULL_HANDLE , VK_NULL_HANDLE , VK_NULL_HANDLE , VK_NULL_HANDLE};
                    cmdBindShadersEXT(cmd , 4 , graphicsStages , shaders);
                }
            }

            return {};
        }


        // THE TEST : copies the layers of cascadePool to the CPU and saves every cascade as two pictures + writes the statistics into the log
        //   cascade_N_linear.png    : the depth as it is ( 0 .. 1 ) , white = 1 = nothing was drawn there
        //   cascade_N_contrast.png  : the same , stretched between the nearest and the farthest drawn texel ( to see the shapes )
        // the statistics : drawn = the texels that are not 1.0 , if it is 0 the cascade is EMPTY ( the culling , the matrix or the draw does not work )
        // the call waits for the GPU : use it when the frame is not recorded ( at the closing )
        void saveCascades(const std::filesystem::path& directory) noexcept
        {
            if(!context || !cascadePool) return;

            const auto log = [](const std::string& text)
            {
                engineLogger(ErrorDataType{MOX_ERROR_TYPE_NONE , text});
            };

            try
            {
                constexpr std::uint32_t resolution = MOX_CSM_RESOLUTION;
                constexpr std::uint32_t layers = MOX_CSM_MAX_CASCADE;
                const std::size_t layerTexels = static_cast<std::size_t>(resolution) * resolution;

                Buffer::GeneralBuffer2<Buffer::BufferType::Host , true>::CreateInfo info{};
                info.context = context;
                info.size = static_cast<VkDeviceSize>(layerTexels) * layers * sizeof(float);
                info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                Buffer::GeneralBuffer2<Buffer::BufferType::Host , true> readback(info);

                const auto result = context->executeSingular([&](VkCommandBuffer& cmd)
                {
                    auto barrier = cascadePool->translate(VK_ACCESS_2_TRANSFER_READ_BIT , VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT);
                    const auto dep = TypicalDependency<1>(&barrier);
                    vkCmdPipelineBarrier2(cmd , &dep);

                    VkBufferImageCopy region{};
                    region.bufferOffset = 0;
                    region.bufferRowLength = 0;
                    region.bufferImageHeight = 0;
                    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
                    region.imageSubresource.mipLevel = 0;
                    region.imageSubresource.baseArrayLayer = 0;
                    region.imageSubresource.layerCount = layers;
                    region.imageOffset = {0 , 0 , 0};
                    region.imageExtent = {resolution , resolution , 1};
                    vkCmdCopyImageToBuffer(cmd , cascadePool->getImage() , VK_IMAGE_LAYOUT_GENERAL , readback.buffer , 1 , &region);
                } , StreamType::Graphics);

                if(!result.has_value())
                {
                    engineLogger(result);
                    return;
                }

                std::filesystem::create_directories(directory);
                const std::vector<float> depth = readback.getBuffetData<float>(static_cast<std::uint32_t>(layerTexels * layers));

                for(std::uint32_t layer = 0 ; layer < layers ; layer++)
                {
                    const float* texels = depth.data() + layerTexels * layer;

                    float minDepth = std::numeric_limits<float>::max();
                    float maxDepth = std::numeric_limits<float>::lowest();
                    std::size_t drawn = 0;
                    for(std::size_t i = 0 ; i < layerTexels ; i++)
                    {
                        const float d = texels[i];
                        if(d < 0.99999f)
                        {
                            drawn++;
                            minDepth = std::min(minDepth , d);
                            maxDepth = std::max(maxDepth , d);
                        }
                    }

                    log(std::format("CSM dump : cascade {} , drawn texels {} of {} ( {:.2f} % ) , depth of the drawn : {:.5f} .. {:.5f}" ,
                        layer , drawn , layerTexels , 100.0 * static_cast<double>(drawn) / static_cast<double>(layerTexels) , drawn ? minDepth : 0.0f , drawn ? maxDepth : 0.0f));

                    std::vector<std::uint8_t> linear(layerTexels);
                    std::vector<std::uint8_t> contrast(layerTexels);
                    const float range = std::max(maxDepth - minDepth , 1e-8f);
                    for(std::size_t i = 0 ; i < layerTexels ; i++)
                    {
                        const float d = std::clamp(texels[i] , 0.0f , 1.0f);
                        linear[i] = static_cast<std::uint8_t>(d * 255.0f + 0.5f);
                        contrast[i] = (texels[i] < 0.99999f) ? static_cast<std::uint8_t>(std::clamp((texels[i] - minDepth) / range , 0.0f , 1.0f) * 235.0f + 0.5f) : 255;
                    }

                    const std::string base = (directory / std::format("cascade_{}" , layer)).string();
                    stbi_write_png((base + "_linear.png").c_str() , resolution , resolution , 1 , linear.data() , resolution);
                    stbi_write_png((base + "_contrast.png").c_str() , resolution , resolution , 1 , contrast.data() , resolution);
                }

                log(std::format("CSM dump : saved into {}" , std::filesystem::absolute(directory).string()));
            }
            catch(std::exception& e)
            {
                log(std::string("CSM dump : failed , ") + e.what());
            }
        }

        ~mCSMPass() noexcept
        {
            processDelete();
        }

    private:

        inline static constexpr VkShaderStageFlags PUSH_STAGES = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT;
        inline static constexpr float DEPTH_BIAS_CONSTANT = 2.0f;
        inline static constexpr float DEPTH_BIAS_SLOPE = 2.5f;

        pShaderPipe2 pipe{};
        CreateInfo inputData{};
        Buffer::BufferBase2* cascadeInfos{nullptr};
        Image::BaseImage* cascadePool{nullptr};
        Source::SceneBuffers::RequestFeaturesFunctionType requestFeatures{};

        void processDelete() noexcept override
        {
            pipe = nullptr;
            inputData = {};
            cascadeInfos = nullptr;
            cascadePool = nullptr;
            requestFeatures = {};
            NodePass::processDelete();
        }

        void processCopy(mCSMPass&& input) noexcept
        {
            pipe = std::move(input.pipe);
            inputData = input.inputData;
            cascadeInfos = input.cascadeInfos;
            cascadePool = input.cascadePool;
            requestFeatures = std::move(input.requestFeatures);
            NodePass::processCopy(std::move(input));
        }

        MOX_NO_DISCARD ErrorDataOutput<void> _implCreatePipe() noexcept
        {
            try
            {
                // cascade , max , capacity , groups : the same struct in cullPass.hlsl ( cascade is read by the mesh shader too )
                VkPushConstantRange range{};
                range.offset = 0;
                range.stageFlags = PUSH_STAGES;
                range.size = sizeof(std::uint32_t) * 4;

                pipe = std::make_shared<ShaderPipe2>(context);
                const auto result = processPipe(pipe.get() , PUSH_STAGES , {range});
                MOX_CHECK_RESULT(result)

                const std::filesystem::path directory = inputData.path_S;

                const auto add = [&](const VkShaderStageFlagBits stage , const VkShaderStageFlags next , const char* file)
                {
                    ShaderObject2::CreateInfo info{};
                    info.context = context;
                    info.currentStage = stage;
                    info.nextStage = next;
                    info.filePath = (directory / file).string();
                    info.pushes = {range};
                    info.layouts = pipe->getLayouts();
                    pipe->addShader(info);
                };

                // the order is the order of pipe->shaders
                add(VK_SHADER_STAGE_COMPUTE_BIT , 0 , "cullPass.hlsl");
                add(VK_SHADER_STAGE_TASK_BIT_EXT , VK_SHADER_STAGE_MESH_BIT_EXT , "taskShader.hlsl");
                add(VK_SHADER_STAGE_MESH_BIT_EXT , VK_SHADER_STAGE_FRAGMENT_BIT , "meshShader.hlsl");
                add(VK_SHADER_STAGE_FRAGMENT_BIT , 0 , "fragmentShader.hlsl");
            }
            catch(std::exception &e)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , "failed to create Pipe for mCSMPass");
            }

            const auto it = cSources.find(Source::CascadeShadow::Name);
            if(it == cSources.end() || !it->second.source)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , "failed to create mCSMPass , since the SourceCluster CascadeShadow is not given");
            }

            {
                const auto result = it->second.source->requestStructure<Buffer::BufferBase2*>("cascadeInfos");
                MOX_CHECK_RESULT(result)
                cascadeInfos = result.value();
            }

            {
                const auto result = it->second.source->requestStructure<Image::BaseImage*>("cascadePool");
                MOX_CHECK_RESULT(result)
                cascadePool = result.value();
            }

            {
                // the features : SceneBuffers is in csm.mox only for this
                const auto buffers = cSources.find(Source::SceneBuffers::Name);
                if(buffers == cSources.end() || !buffers->second.source)
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , "failed to create mCSMPass , since the SourceCluster SceneBuffers is not given");
                }

                const auto result = buffers->second.source->requestFunction<Source::SceneBuffers::RequestFeaturesFunctionType>(Source::SceneBuffers::RequestFeaturesFunctionName);
                MOX_CHECK_RESULT(result)
                requestFeatures = result.value();
            }

            return {};
        }
    };

    MOX_DECLARE_PTR_STRUCTURE(mCSMPass)
    MOX_REGISTRATE_NODE_CHILD(mCSMPass)
}
}
