#pragma once

#include "NodeRegister.hpp"
#include "../moxSourceCluster/SceneBuffers.hpp"

namespace mox
{
namespace utils
{

    class NodeChild : public NodePass
    {   
    public:

        using ConditionFunction = ::mox::utils::ConditionFunction;

        SetTypicalOperators(NodeChild)

        explicit NodeChild(moxContext2* context , const MDL::MDLNode& node) : NodePass(context , node.name)
        {
            this->node = node;
            const auto pathResult = _implGetMoxFilePath();
            if(!pathResult)
            {
                MVE_LOG(pathResult)
                Destroy();
                THROW_MESSAGE;
            }
            const auto result = initFile(pathResult.value());
            if(!result)
            {
                MVE_LOG(result)
                Destroy();
                THROW_MESSAGE;
            }   
        }

        explicit NodeChild(moxContext2* context , const MDL::MDLNode& node , ConditionFunction&& function) : NodePass(context , node.name)
        {
            this->node = node;
            const auto pathResult = _implGetMoxFilePath();
            if(!pathResult)
            {
                MVE_LOG(pathResult)
                Destroy();
                THROW_MESSAGE;
            }
            const auto result = initFile(pathResult.value());
            if(!result)
            {
                MVE_LOG(result)
                Destroy();
                THROW_MESSAGE;
            }   
            if(function)   // empty ( nullptr ) : a node without a condition does not need SceneBuffers
            {
                conFunction = std::move(function);
                if(!_implContainsSceneBuffers())
                {
                    // error here
                    const ErrorDataType error = {MOX_ERROR_TYPE_FAILED , std::format("failed to create NodeChild named -> {} , since it doesnt contain SceneBuffers" , node.name)}; 
                    engineLogger(error);
                    Destroy();
                    THROW_MESSAGE;
                }
            }
        }
        
        bool getDispatchStatus() const noexcept
        {
            return extent.has_value();
        }

        void setDispatch(VkExtent3D ext) noexcept
        {
            extent = ext;
        }

        bool requestExecution() const noexcept override
        {
            if(!conFunction.has_value()) return true;

            // asked here and not in initPass : a child with its own initPass needs the features too
            if(!requestFeatures)
            {
                const auto result = _implFindFeatures();
                if(!result.has_value())
                {
                    engineLogger(result);
                    return false;
                }
            }

            return conFunction.value()(requestFeatures());
        }
        
        MOX_NO_DISCARD virtual ErrorDataOutput<void> initPass() noexcept override
        {
            if(_implIsAutoNode())
            {
                try
                {
                    // if the type is typical we create our own pipe

                    std::vector<VkPushConstantRange> pushes{};
                    {
                        const auto data = _implGetPushConstantStructure();
                        if(data.has_value())
                        {
                            pushes.push_back(data.value());
                        }
                    }


                    ownPipe = std::make_shared<ShaderPipe2>(context);

                    {
                        const auto result = processPipe(ownPipe.value().get() , VK_SHADER_STAGE_COMPUTE_BIT , pushes);
                        [[unlikely]] MOX_CHECK_RESULT(result)
                    }                

                    {
                        const auto result = NodeSetupData(ownPipe.value().get());
                        MOX_CHECK_RESULT(result)
                    }

                    std::string shaderPath{};

                    {
                        const auto result = NodeGetShaderPath();
                        MOX_CHECK_RESULT(result)
                        shaderPath = result.value().string();
                    }

                    {
                        ShaderObject2::CreateInfo info{};
                        info.context = context;
                        info.currentStage = VK_SHADER_STAGE_COMPUTE_BIT;
                        info.nextStage = 0;
                        info.filePath = shaderPath;
                        info.layouts = ownPipe.value()->getLayouts();
                        info.pushes = pushes;

                        ownPipe.value()->addShader(info);
                    }

                }
                catch(std::exception& e)
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_FAILED_CREATION , std::format("failed to create personal shader pipe named -> {}" , node.name));
                }
            }
            else
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_FAILED , std::format("the NodeChild that is not typical or compute should have a overwritten initPass! Consider to check Child -> {}" , node.name));
            }

            return {};
        }


        virtual ErrorDataOutput<void> executePass(VkCommandBuffer &cmd) noexcept override
        {
            if(_implIsAutoNode())
            {
                if(!ownPipe.has_value())
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_FAILED , std::format("failed to execute NodeChild -> {} , since initPass did not create the pipe" , node.name));
                }

                bindAutoDescriptorBuffers(cmd , VK_PIPELINE_BIND_POINT_COMPUTE , ownPipe.value()->layout.get());
                const auto result = bindBarrier(cmd);
                MOX_CHECK_RESULT(result)

                VkShaderEXT shaders[1] = {ownPipe.value()->shaders[0]->shader};
                VkShaderStageFlagBits stage[1] = {VK_SHADER_STAGE_COMPUTE_BIT};

                cmdBindShadersEXT(cmd , 1 , stage , shaders);

                pushConstant(cmd);

                if(node.indirectData.has_value())
                {
                    const auto result = NodeExecuteIndirectBuffer(cmd);
                    [[unlikely]] MOX_CHECK_RESULT(result)
                }
                else
                {
                    vkCmdDispatch(cmd , preSetDispatchExtent.width , preSetDispatchExtent.height , preSetDispatchExtent.depth);
                }

                shaders[0] = nullptr;

                cmdBindShadersEXT(cmd , 1 , stage , shaders);
            }
            else
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_FAILED , std::format("the NodeChild that is not typical or compute should have a overwritten executePass! Consider to check Child -> {}" , node.name));
            }

            return {};
        }

        ~NodeChild() noexcept
        {
            Destroy();
        }

    protected:


        void Destroy() noexcept
        {
            pPipe = nullptr;
            node = {};
            ownPipe = nullptr;
            indirectBuffer = nullptr;
            requestFeatures = {};
        }

        ErrorDataOutput<std::filesystem::path> NodeGetShaderPath(const std::string name = MDL::MDLDefaultShaderName) const noexcept
        {

            const auto it = node.nodePathes.find(name);
            if(it == node.nodePathes.end())
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("NodeChild {} : there is no shader path named -> {}" , node.name , name));
            }

            const auto& path = it->second;

            if(path.type == MDL::MDLNodePathType::Short)
            {
                [[unlikely]] if(!path.shaderShortPath.has_value())
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("NodeChild {} : the short shader path is undefined" , node.name));
                }

                // under ../Shaders , the same as the .mox file
                return _implProjectPath(path.shaderShortPath.value() + ".hlsl");
            }
            else if(path.type == MDL::MDLNodePathType::Full)
            {
                [[unlikely]] if(!path.shaderFullPath.has_value())
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("NodeChild {} : the full shader path is undefined" , node.name));
                }

                return _implProjectPath(path.shaderFullPath.value());
            }

            MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("NodeChild {} : unknown type of the shader path" , node.name));
        }

        std::string NodeShaderStem() const
        {
            const auto result = _implGetMoxFilePath();
            if(!result.has_value()) THROW_MESSAGE;
            std::filesystem::path path = result.value();
            return path.replace_extension().generic_string();
        }

        Buffer::BufferBase2* NodeGetIndirectBuffer() const noexcept
        {
            return indirectBuffer;
        }

        MOX_NO_DISCARD ErrorDataOutput<void> NodeExecuteIndirectBuffer(VkCommandBuffer& cmd) noexcept
        {
            return _implExecuteIndirect(cmd);
        }

        const VkExtent3D NodeGetDispatch() const noexcept
        {
            return preSetDispatchExtent;
        }

        ErrorDataOutput<void> NodeSetupData(ShaderPipe2* pipe)
        {
            pPipe = pipe;
            const auto result = _implSetupPushConstant();
            MOX_CHECK_RESULT(result)

            indirectBuffer = nullptr;

            {
                const auto result = _implFindIndirectBuffer();
                MOX_CHECK_RESULT(result)
            }

            // an indirect node takes the amount of groups from the buffer
            if(node.indirectData.has_value()) return {};

            if(!isDispatchDeclared())
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("NodeChild {} : the .mox file has no [dispatch: X , Y , Z] line" , node.name));
            }

            if(!extent.has_value())
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("NodeChild {} : setDispatch has to be called before initPass" , node.name));
            }

            const auto dispatch = getDispatchSize();
            const auto& value = extent.value();

            preSetDispatchExtent.width = (value.width - 1 + dispatch.width) / dispatch.width;
            preSetDispatchExtent.height = (value.height - 1 + dispatch.height) / dispatch.height;
            preSetDispatchExtent.depth = (value.depth - 1 + dispatch.depth) / dispatch.depth;

            return {};
        }


        void pushConstant(VkCommandBuffer& cmd)
        {
            _implPushConstant(cmd);
        }

    private:
        
        MDL::MDLNode node{};
        std::optional<ConditionFunction> conFunction{};
        mutable Source::SceneBuffers::RequestFeaturesFunctionType requestFeatures{};
        std::optional<VkExtent3D> extent{};

        VkExtent3D preSetDispatchExtent{};

        Buffer::BufferBase2* indirectBuffer{};

        std::optional<ShaderPipe2*> pPipe{};
        std::optional<pShaderPipe2> ownPipe{};

        void* pPushConstant = nullptr;

        // all above
        // get mox file path <- based on type of the node

        __global__ const std::filesystem::path _implProjectPath(const std::filesystem::path& path) noexcept
        {
            static const std::filesystem::path origin = "../Shaders";   
            return origin / path;
        }

        bool _implIsAutoNode() const noexcept   // the node does everything by itself
        {
            return node.type == MDL::MDLNodeType::Typical || node.type == MDL::MDLNodeType::Compute;
        }

        ErrorDataOutput<void> _implFindFeatures() const noexcept
        {
            const auto it = cSources.find(Source::SceneBuffers::Name);
            if(it == cSources.end() || !it->second.source)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("NodeChild {} : the condition needs SceneBuffers" , node.name));
            }

            const auto result = it->second.source->template requestFunction<Source::SceneBuffers::RequestFeaturesFunctionType>(Source::SceneBuffers::RequestFeaturesFunctionName);
            MOX_CHECK_RESULT(result)

            requestFeatures = result.value();
            return {};
        }

        bool _implContainsSceneBuffers() const noexcept // true if there is a scene buffers , or false if not 
        {

            const auto it = cSources.find(Source::SceneBuffers::Name);
            return it != cSources.end();
        }

        ErrorDataOutput<MDL::MDLNodePushConstant> _implGetPushConstant()
        {
            if(!node.pushConstant.has_value())
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to process NodeChild named -> {} , since the push constant is undefined" , node.name));
            }
            return node.pushConstant.value();
        } 

        std::optional<VkPushConstantRange> _implGetPushConstantStructure()
        {
            if(!node.pushConstant.has_value()) return{};
            VkPushConstantRange range{};
            range.offset = 0;
            range.size = sizeof(uint32_t);
            range.stageFlags = VK_SHADER_STAGE_ALL;
            return range;
        }

        ErrorDataOutput<void> _implSetupPushConstant()
        {
            pPushConstant = nullptr;
            if(!node.pushConstant.has_value()) return {};   // a node without a push constant is fine

            if(node.pushConstant.value().type == MDL::MDLPushConstantType::BasedOnSource)
            {
                const auto it = cSources.find(node.pushConstant.value().pushConstantSource);
                if(it == cSources.end() || !it->second.source)
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("NodeChild {} : there is no source cluster -> {} for the push constant" , node.name , node.pushConstant.value().pushConstantSource));
                }

                if(!it->second.source->containsParameters())
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("NodeChild {} : the source cluster -> {} has no parameters" , node.name , node.pushConstant.value().pushConstantSource));
                }

                const auto paramResult = it->second.source->getRawParameter(node.pushConstant.value().pushConstantName);
                MOX_CHECK_RESULT(paramResult)
                pPushConstant = paramResult.value();
            }
            else
            {
                bool useInteget = node.pushConstant.value().type == MDL::MDLPushConstantType::Integer;
                pPushConstant = useInteget ? (void*)&node.pushConstant.value().iValue : (void*)&node.pushConstant.value().fValue;
            }
            return {};
        }

        void _implPushConstant(VkCommandBuffer& cmd) noexcept
        {
            if(!node.pushConstant.has_value()) return;
            if(!pPipe.has_value() || !pPushConstant) return;
            static const std::uint32_t size = sizeof(uint32_t); // since the parameter cannot be bigger than 4 bytes
            vkCmdPushConstants(cmd , pPipe.value()->layout->layout ,VK_SHADER_STAGE_ALL , 0 , size , pPushConstant ); // stage all since we dont 
        }


        // INDIRECT DATA


        ErrorDataOutput<void> _implFindIndirectBuffer() noexcept
        {
            if(!node.indirectData.has_value()) return {};

            const auto it = cSources.find(node.indirectData.value().BufferSource);
            if(it == cSources.end() || !it->second.source)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("NodeChild {} : there is no source cluster -> {} for the indirect buffer" , node.name , node.indirectData.value().BufferSource));
            }

            const auto indirectResult = it->second.source->getIndirectBuffer(node.indirectData.value().BufferName);
            MOX_CHECK_RESULT(indirectResult)

            indirectBuffer = indirectResult.value();

            return {};
        }


        ErrorDataOutput<void> _implExecuteIndirect(VkCommandBuffer& cmd) noexcept
        {
            [[unlikely]] if(!indirectBuffer)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_FAILED , std::format("failed to dispatch indirect buffer , since the indirect buffer for the source cluster named -> {} is undefined" , node.name));
            }

            {
                auto bar = indirectBuffer->translateBuffer(VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT , VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT);
                const auto dep = TypicalDependency<1>(&bar);
                vkCmdPipelineBarrier2(cmd , &dep);
            }

            vkCmdDispatchIndirect(cmd , indirectBuffer->buffer , 0);

            return {};
        }


        ErrorDataOutput<const std::filesystem::path> _implGetMoxFilePath() const noexcept
        {

            if(node.type == MDL::MDLNodeType::Multipass)
            {
                if(!node.sharedMoxFile.has_value()) 
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_FAILED , std::format("failed to create Node named -> {} , since the mox path is undefined", node.name));
                }

                return _implProjectPath(node.sharedMoxFile.value());
            }
            else
            {

                if(!node.nodePathes.contains(MDL::MDLDefaultShaderName))
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failedt to create Node named -> {} , since the Shader path is undefiend" , node.name));
                }
                const auto& originPath = node.nodePathes.at(MDL::MDLDefaultShaderName);
                if(originPath.type == MDL::MDLNodePathType::Short)
                {

                    if(!originPath.shaderShortPath.has_value()) 
                    {
                       MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failedt to create Node named -> {} , since the Shader short path is undefiend" , node.name));
                    }

                    const auto& sPath = originPath.shaderShortPath.value();
                    const std::filesystem::path fPath = sPath + ".mox";
                    return _implProjectPath(fPath);

                }
                else if(originPath.type == MDL::MDLNodePathType::Full)
                {

                    if(!originPath.moxPath.has_value()) 
                    {
                       MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failedt to create Node named -> {} , since the Shader full path is undefiend" , node.name));
                    }

                    return _implProjectPath(originPath.moxPath.value());
                }
                else [[unlikely]]
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failedt to create Node named -> {} , since the mox file is undefined , Path type to be exact " , node.name));
                }
            }

            return {};
        }
        

    };

    MOX_DECLARE_PTR_STRUCTURE(NodeChild)
}
}
