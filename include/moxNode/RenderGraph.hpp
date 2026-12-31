#pragma once

#include <unordered_set>
#include "NodePass.hpp"
#include "GpuTimers.hpp"
#include "../SourceRegister/SourceRegister.hpp"
#include "../moxSourceCluster/SceneBuffers.hpp"
#include "../moxSourceCluster/SceneImages.hpp"
#include "../moxSourceCluster/SceneReSTIR.hpp"
#include "../moxSourceCluster/TextureHub.hpp"
#include "../moxSourceCluster/LightHub.hpp"
#include "../moxSourceCluster/VolSource.hpp"
#include "../moxSourceCluster/BloomSource.hpp"
#include "../moxSourceCluster/CascadeShadow.hpp"
#include "../moxSourceCluster/RSP.hpp"
#include "../moxSourceCluster/HRC.hpp"
#include "../moxSourceCluster/Lichen.hpp"
#include "../AI/NRC/NRC.hpp"
#include "../AI/NKPD/NKPD.hpp"
#include "../AI/JDU/JDU.hpp"
#include "../AI/MUD/MUD.hpp"
#include "../AI/SWAMP/SWAMP.hpp"
#include "../moxObject/VertexHeap.hpp"
#include "../moxSourceCluster/AtmoScat.hpp"
#include "../moxSourceCluster/MOSS.hpp"
#include "../NodeFamily/NodeFamily.hpp"

namespace mox
{

    struct moxNodeRenderParameter
    {
        BufferOrImage source{};
        moxNodeBindingType type{};
    };

    template<typename T>
    concept _isPointer_ = std::is_pointer_v<T>;

    // a buffer or an image ( Texture , Skybox , FrameTarget , MultiView ) : a pointer to the heir of BaseImage or to BufferBase2
    template<typename T>
    concept _moxNodeRenderType_ = _isPointer_<T> && (std::is_convertible_v<T , Image::BaseImage*> || std::is_same_v<T , Buffer::BufferBase2*>);

    class RenderGraph final
    {
    public:

        RenderGraph() = default;
        // the context is for the clusters which the graph creates itself ( it is not owned )
        explicit RenderGraph(moxContext2* context) noexcept : context(context) {}
        RenderGraph(RenderGraph& input) = delete;
        RenderGraph(const RenderGraph& input) = delete;
        RenderGraph& operator=(RenderGraph& input) = delete;
        RenderGraph& operator=(const RenderGraph& input) = delete;

        RenderGraph(RenderGraph&& input) noexcept
        {
            processCopy(std::move(input));
        }

        RenderGraph& operator=(RenderGraph&& input) noexcept
        {
            if(this == &input) return *this;
            processCopy(std::move(input));
            return *this;
        }

        template<typename T>
        requires _moxNodeRenderType_<T>
        MOX_NO_DISCARD ErrorDataOutput<void> bindSource(T source , const std::string name) noexcept 
        {
            return _implBindSource(source , name);
        }

        MOX_NO_DISCARD ErrorDataOutput<void> bindSourceCluster(SourceCluster* source) noexcept __attribute__((nonnull))
        {
            return _implBindCluster(source);
        }

        MOX_NO_DISCARD ErrorDataOutput<void> bindNodePass(NodePass* pass , const std::string& name) noexcept
        {
            return _implProcessNodePass(pass , name);
        }

        MOX_NO_DISCARD ErrorDataOutput<void> executePath(VkCommandBuffer &cmd , const std::string& path) noexcept
        {
            return _implExecutePath(cmd , path);
        }

        // the time of every pass on the GPU ( see GpuTimers.hpp ) : the pointer is not owned , nullptr = no timers
        void setTimers(GpuTimers* newTimers) noexcept
        {
            timers = newTimers;
        }

        template<typename T>
        T* getSource(const std::string &name) const noexcept
        {
            const auto it = generalClusters.find(name);
            if(it == generalClusters.end()) return nullptr;
            else return static_cast<T*>(it->second.get());
        }

        // creates the cluster T ( if there is none ) and binds it : the ownership is shared with the caller , so it can outlive the graph
        template<typename T>
        MOX_NO_DISCARD ErrorDataOutput<void> createSource(std::shared_ptr<T>& target) noexcept
        {
            const auto result = _implCreateCluster(T::Name);
            MOX_CHECK_RESULT(result)

            const auto it = generalClusters.find(T::Name);
            if(it == generalClusters.end())
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("the cluster is bound from outside , the graph does not own it , named -> {}" , T::Name));
            }

            target = std::static_pointer_cast<T>(it->second);
            return {};
        }

        // add family

        ErrorDataOutput<void> AddFamily(const utils::NodeFamily* family , const std::string& name) noexcept
        {
            return _implProcessNodeFamily(family , name);
        }

    private:

        using ExecutableFunction = std::function<ErrorDataOutput<void>(VkCommandBuffer& , GpuTimers*)>;

        void processCopy(RenderGraph&& input) noexcept
        {
            processDelete();
            executables = std::move(input.executables);
            passNames = std::move(input.passNames);
            generalBuffer = std::move(input.generalBuffer);
            clusters = std::move(input.clusters);
            generalClusters = std::move(input.generalClusters);
            timers = input.timers;
            context = input.context;
        }

        moxContext2* context{nullptr};
        GpuTimers* timers{nullptr};

        void processDelete() noexcept
        {
            executables.clear();
            passNames.clear();
            generalBuffer.clear();
            clusters.clear();
            generalClusters.clear(); // the owned ones : after the passes and the raw pointers
        }
        std::unordered_map<std::string , std::shared_ptr<SourceCluster>> generalClusters{};
        std::unordered_map<std::string , std::unordered_set<std::string>> passNames{};   // of every path : the same pass can not be added twice
        std::unordered_map<std::string , moxNodeRenderParameter> generalBuffer{};
        std::unordered_map<std::string ,SourceCluster*> clusters{};
        std::unordered_map<std::string , std::vector<ExecutableFunction>> executables{};
        
        ErrorDataOutput<void> _implProcessNodeFamily(const utils::NodeFamily* family , const std::string& path) noexcept
        {

            if(!family)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to process NodeFamily for RenderGraph -> {} , since the family is nullptr" , family->GetName()));
            }

            for(auto& node : family->requiredOrder)
            {
                const auto result = _implProcessNodePassBody(node , path);
                MOX_CHECK_RESULT(result)
            }

            return {};
        }

        ErrorDataOutput<void> _implCreateCluster(const std::string& name) noexcept
        {
            if(!context)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to create cluster , since the context is nullptr , named -> {}" , name));
            }

            if(clusters.contains(name)) return {};

            try
            {
                std::shared_ptr<SourceCluster> cluster = utils::SourceRegister::createSource(context , name);
                if(!cluster)
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to create cluster , since there is no cluster with such name , named -> {}" , name));
                }

                const auto result = _implBindCluster(cluster.get());
                MOX_CHECK_RESULT(result)

                generalClusters.insert({name , std::move(cluster)});
            }
            catch(std::exception&e)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to create cluster , named -> {}" , name));
            }

            return {};
        }

        // add source

        template<typename T>
        requires _moxNodeRenderType_<T>
        MOX_NO_DISCARD ErrorDataOutput<void> _implBindSource(T source , const std::string name) noexcept
        {
            try{
                constexpr bool isBuffer = std::is_same_v<T , Buffer::BufferBase2*>;
                constexpr const char* typeName = isBuffer ? "BufferBase2" : "image";

                if(name.empty())
                {
                    return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to process bind the {} for GR , since name is empty" , typeName)});
                }

                if(!source)
                {
                    return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to process bind the {} for GR , since the pointer is null , name -> {}" , typeName , name)});
                }

                // the required handle inside the class
                if constexpr(isBuffer)
                {
                    if(!source->buffer)
                    {
                        return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to process bind the BufferBase2 for GR , since the VkBuffer is nullptr , name -> {}", name)});
                    }
                }
                else // an image
                {
                    if(!source->ViewAt(0 , 0))
                    {
                        return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to process bind the image for GR , since the image View is nullptr , name -> {}", name)});
                    }
                }

                const auto it = generalBuffer.find(name);
                if(it != generalBuffer.end()) // if it exists
                {
                    // the same kind : a buffer is bound as a buffer , an image as an image
                    const bool sameKind = isBuffer ? std::holds_alternative<Buffer::BufferBase2*>(it->second.source) : std::holds_alternative<Image::BaseImage*>(it->second.source);
                    if(!sameKind) // if its not the same type
                    {
                        return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to process bind the {} for GR , since the generalBuffer already contains the name , but with a different type , consider to change the name of the binding , name -> {}", typeName , name)});
                    }

                    return {}; // if the type is the same , and it already exists
                }

                moxNodeRenderParameter data{};
                data.type = isBuffer ? moxNodeBindingBuffer : moxNodeBindingImage;
                if constexpr(isBuffer) data.source = source;
                else data.source = static_cast<Image::BaseImage*>(source);

                generalBuffer.insert({name , std::move(data)});

                return {};
            }
            catch(std::exception &e)
            {
                return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to process bind the source for GR , exception , name -> {}" , name)});
            }
        }

        // add Source Cluster

        MOX_NO_DISCARD ErrorDataOutput<void> _implBindCluster(SourceCluster* source) noexcept
        {

            if(!source) 
            {
                return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , "failed to process GR Source cluster , since its null pointer"});
            }

            const std::string name = source->requestName();
            if(name.empty())
            {
                return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , "failed to process Source Cluster , since the name of it is nulltr"});
            }

            if(clusters.contains(name))
            {
                if(clusters[name] != source)
                {
                    return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to process binding the SOurce Graph for GR , since it already exists in GR , but different pointer , consider to rename the Source graph , name -> {}"  , name)});
                }
                return {};
            }

            clusters.insert(std::pair<std::string , SourceCluster*>(name , source));
            return {};
        }
        // add nodePass

        MOX_NO_DISCARD ErrorDataOutput<void> _implProcessNodePass(NodePass* pass , const std::string &path) noexcept
        {
            try
            {
                return _implProcessNodePassBody(pass , path);
            }
            catch(const std::exception& e)
            {
                return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("exception while binding the NodePass -> {} , path -> {} , what -> {}" , pass ? pass->getPassName() : std::string("nullptr") , path , e.what())});
            }
            catch(...)
            {
                return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("unknown exception while binding the NodePass -> {} , path -> {}" , pass ? pass->getPassName() : std::string("nullptr") , path)});
            }
        }

        MOX_NO_DISCARD ErrorDataOutput<void> _implProcessNodePassBody(NodePass* pass , const std::string &path)
        {

            if(!pass)
            {
                return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , "failed to process binding the NodePass , since it contains the nullptr"});
            }   

            if(path.empty())
            {
                return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , "failed to process binding the nodePass , since the path of which GR to use , is null"});
            }

            const std::string name = pass->getPassName();
            if(name.empty())
            {
                return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to process binding the nodePass , since the name of pass itself is empty , source -> {}" , path)});
            }

            if(const auto pathIt = passNames.find(path); pathIt != passNames.end() && pathIt->second.contains(name)) // the same pass can not be added twice to one path
            {
                return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to process binding the nodePass , since the pass already exists in the path , pass -> {} , path -> {}" , name , path)});
            }


            if(!pass->is_complete())
            {
                {
                    const auto requestResult = pass->sendRequest();
                    if(!requestResult.has_value()) return std::unexpected(requestResult.error());
                    const auto& request = requestResult.value();
                    std::vector<moxNodeRenderFeedback> fd;
                    fd.reserve(request.size());
                    for(const auto& rq : request)
                    {
                        // request can be 2 types , from general buffer of GR , or from source cluster
                        if(rq.requestType == moxNodePassRequestSet)
                        {

                            if(rq.name == moxNodeRenderGeneralSet) continue;

                            SourceCluster* pSource = nullptr;

                            bool supportedCreation = rq.name != Source::VertexHeap::Name && rq.name != Source::AtmoScat::Name;
                            bool foundedInGeneral = false;

                            if(supportedCreation && !clusters.contains(rq.name))
                            {
                                const auto result = _implCreateCluster(rq.name);
                                if(!result.has_value()) return std::unexpected(result.error());
                            }

                            {
                                const auto it = generalClusters.find(rq.name);
                                // there is no throwing error , since the cluster might be in @clusters
                                if(it != generalClusters.end())
                                {
                                    pSource = it->second.get();
                                    foundedInGeneral = true;
                                }
                            }

                            const auto it = clusters.find(rq.name); // Cluster cannot have nullptr , since there is a check in adding the source

                            // there 
                            if(it == clusters.end() && !foundedInGeneral)
                            {
                                return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to process NodePass creation , name -> {} , since the cluster requested - doesnt exist , Cluster Source Requested -> {}" , name , rq.name)});
                            }
                            else
                            {
                                if(!foundedInGeneral) pSource = it->second;
                            }

                            moxNodeRenderFeedback data{};
                            data.type = moxNodePassRequestSet;
                            data.name = rq.name;
                            data.set = pSource;
                            data.attachment = {};

                            fd.push_back(data);
                        }   
                        else if(rq.requestType == moxNodePassRequestAttachment)
                        {
                            if(!generalBuffer.contains(rq.name)) // attachment doesnt exist in the general buffer of GR
                            {
                                return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to process binding for NodePass name -> {} , due to attachment not existing , attachment name -> {}" , name , rq.name)});
                            }

                            // now we check the type
                            const auto& contained = generalBuffer.at(rq.name);
                            if(contained.type != rq.bindingType) // the type isnt the same as the provided one
                            {
                                return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to process binding for NodePass name -> {} , due to attachment being different type , attachment name -> {}" , name , rq.name)});
                            }

                            moxNodeRenderFeedback data{};
                            data.type = moxNodePassRequestAttachment;
                            data.name = rq.name;
                            data.attachment = contained.source;
                            data.set = nullptr;

                            fd.push_back(data);
                        }
                        else return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to analyze the requested NodePass , since the request type is undefined , pass -> {}" , name)});
                    }

                    {
                        const auto result = pass->analyzeFeedBack(fd);
                        if(!result.has_value()) return result;
                    }

                    {
                        const auto result = pass->initPass();
                        if(!result.has_value()) return result;
                    }
                }

                pass->mark_completed();
            }

            executables[path].push_back([pass , name](VkCommandBuffer& cmd , GpuTimers* timers) -> ErrorDataOutput<void>
            {
                if(!pass->requestExecution()) return {};

                if(timers) timers->passBegin(cmd , name);
                const auto result = pass->executePass(cmd);
                if(timers) timers->passEnd(cmd);
                return result;
            });
            passNames[path].insert(name);

            return {};
        }

        // execute passes
        MOX_NO_DISCARD ErrorDataOutput<void> _implExecutePath(VkCommandBuffer &cmd , const std::string& path) noexcept
        {

            const auto it = executables.find(path);
            if(it == executables.end())
            {
                return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to execute GR , since the path is not existing -> {}" , path)});
            }

            for(const auto& execute : it->second)
            {
                const auto result = execute(cmd , timers);
                if(!result.has_value()) return result;
            }

            return {};
        }
    };

    MOX_DECLARE_PTR_STRUCTURE(RenderGraph)
}