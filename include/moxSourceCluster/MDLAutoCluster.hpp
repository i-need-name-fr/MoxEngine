#pragma once

#include "SourceCluster.hpp"
#include "../MDLCompiler/MDLLib.hpp"
#include <algorithm>
#include <filesystem>
#include <source_location>

namespace mox
{
namespace MDL
{
    // ONLY 
    class MDLAutoCluster : public SourceCluster
    {
    public:

        SetTypicalOperators(MDLAutoCluster)

        explicit MDLAutoCluster(moxContext2* context , const std::string& name , std::source_location location = std::source_location::current())  : SourceCluster(context , name)
        {

            const std::filesystem::path dir = std::filesystem::path(location.file_name()).parent_path();
            const std::filesystem::path file = name + ".smox";
            path = dir / file;
            if(!std::filesystem::exists(path))
            {
                engineLogger({MOX_ERROR_TYPE_CRITICAL , std::format("failed to create MDLAutoCluster , since the file smox doesnt exist , required file -> {}" , path.string())});
                imp = nullptr;
                THROW_MESSAGE;
            }

            // the smox is read here , so the parameters can be asked before the descriptors are created
            ErrorDataOutput<void> result;
            imp = std::make_shared<MDLImporter>(path , result);
            if(!result.has_value())
            {
                engineLogger(result);
                imp = nullptr;
                THROW_MESSAGE;
            }
        }

        MOX_NO_DISCARD virtual const bool containsParameters() const noexcept override final
        {
            return true; // always true meaning that it MIGHT have parameters
        }

        MOX_NO_DISCARD virtual ErrorDataOutput<void*> getRawParameter(const std::string& name) const noexcept override 
        {
            const auto result = getParameter(name);
            MOX_CHECK_RESULT(result)

            // the VALUE of the parameter , it lives in the importer of this cluster ( a push constant reads 4 bytes from here )
            MVEParameter& data = const_cast<MVEParameter&>(result.value().get());
            if(data.type == MVEParameterType::Int) return static_cast<void*>(&data.iValue);
            if(data.type == MVEParameterType::Float) return static_cast<void*>(&data.fValue);

            MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("MDLAutoCluster {} : the parameter {} has to be a number , file -> {}" , this->name , name , path.string()));
        }

        virtual ~MDLAutoCluster()
        {
            imp = nullptr;
        }

    protected:

        

        ErrorDataOutput<void> CreateDescriptorBuffer_Layouts() noexcept
        {
            return _implCreateDescriptorBuffer_Layouts();
        }

        ErrorDataOutput<std::reference_wrapper<const MVEParameter>> getParameter(const std::string &__name) const noexcept
        {
            return imp->getParameter(__name);
        }

        // a "string" parameter of the smox which has to be there and not to be empty , a shader path for example
        MOX_NO_DISCARD ErrorDataOutput<std::string> getStringParameter(const std::string &__name) const noexcept
        {
            const auto result = getParameter(__name);
            if(!result.has_value()) return std::unexpected(result.error());

            const MVEParameter& data = result.value();
            if(data.type != MVEParameterType::String || data.sValue.empty())
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("MDLAutoCluster {} : the parameter {} has to be a not empty string , file -> {}" , name , __name , path.string()));
            }

            return data.sValue;
        }

        // by default an image is bound by its view of the layer 0 . if the shader needs another one ( fullView of an array , storageView of a cube ) , it is given here before CreateDescriptorBuffer_Layouts()
        void _implUseView(const std::string& sourceName , const VkImageView view) noexcept
        {
            views.insert_or_assign(sourceName , view);
        }

    private:

        pMDLImporter imp = nullptr;
        std::filesystem::path path;
        std::unordered_map<std::string , VkImageView> views;

        MOX_NO_DISCARD ErrorDataOutput<moxSource> _implFindBinding(const std::string& sourceName , const VkDescriptorType type) const noexcept
        {
            const auto it = sources.find(sourceName);
            if(it == sources.end())
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("MDLAutoCluster {} : the source {} is in the smox file , but it was not added with _implAddSource , file -> {}" , name , sourceName , path.string()));
            }

            const moxSource source = it->second;
            bool sameType = false;
            const char* expected = "";

            if(type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
            {
                sameType = std::holds_alternative<Buffer::BufferBase2*>(source);
                expected = "a buffer";
            }
            else if(type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE || type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)
            {
                sameType = std::holds_alternative<Image::BaseImage*>(source);
                expected = "an image";
            }
            else if(type == VK_DESCRIPTOR_TYPE_SAMPLER)
            {
                sameType = std::holds_alternative<Sampler*>(source);
                expected = "a sampler";
            }
            else if(type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR)
            {
                sameType = std::holds_alternative<AccelerationStructure*>(source);
                expected = "an acceleration structure";
            }
            else
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("MDLAutoCluster {} : unsupported descriptor type of the source {}" , name , sourceName));
            }

            if(!sameType)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("MDLAutoCluster {} : the source {} has to be {} , as it is written in the smox file -> {}" , name , sourceName , expected , path.string()));
            }

            if(std::visit([](const auto* pointer) { return pointer == nullptr; } , source))
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("MDLAutoCluster {} : the source {} is nullptr" , name , sourceName));
            }

            return source;
        }

        ErrorDataOutput<void> _implCreateDescriptorBuffer_Layouts() noexcept
        {
            try
            {

                const auto checkResult = imp->getSortedBindings();
                MOX_CHECK_RESULT(checkResult);
                const auto bindings = checkResult.value();

                if(bindings.empty())
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("MDLAutoCluster {} : the smox file has no descriptors , file -> {}" , name , path.string()));
                }

                containsPingPong = std::ranges::any_of(bindings , [](const MVEDescriptorInfo& b) { return b.hasPingpong != 0; });

                dlayouts.resize(1);
                dbuffers.resize( containsPingPong ? 2 : 1);

                {
                    std::vector<DescriptorLayoutData> data(bindings.size());
                    for(uint32_t id = 0 ; id < bindings.size() ; id++)
                    {
                        const MVEDescriptorInfo& b = bindings[id];

                        // a ping pong resource needs both of its sources , since the descriptor buffers swap them
                        const uint32_t sides = b.hasPingpong ? 2 : 1;
                        for(uint32_t side = 0 ; side < sides ; side++)
                        {
                            const auto result = _implFindBinding(b.hasPingpong ? moxPingPongName(b.name , side) : b.name , b.dType);
                            MOX_CHECK_RESULT(result);
                        }

                        // if the type is supported
                        data[id] = {b.dType , 1};
                    }

                    DescriptorLayout::CreateInfo info{};
                    info.context = context;
                    info.data =data;
                    info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
                    info.pNext = nullptr;
                    info.stage = VK_SHADER_STAGE_ALL;
                    dlayouts[0] = std::make_shared<DescriptorLayout>(info);
                }

                {
                    for(uint32_t i = 0 ; i < dbuffers.size() ; i++)
                    {

                        std::vector<DescriptorData2> data(bindings.size());

                        for(uint32_t id = 0 ; id < bindings.size() ; id++)
                        {
                            // now we process all the bindings
                            const MVEDescriptorInfo& b = bindings[id];

                            const std::string sourceName = b.hasPingpong ? moxPingPongName(b.name , moxPingPongIndex(i , b.pingPongIndex)) : b.name;

                            const auto result = _implFindBinding(sourceName , b.dType);
                            MOX_CHECK_RESULT(result);
                            const moxSource bind = result.value();

                            if(b.dType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || b.dType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
                            {

                                Buffer::BufferBase2* buf = std::get<Buffer::BufferBase2*>(bind);
                                data[id] = DescriptorData2::createData(buf , b.dType , id , 0);

                            }
                            else if(b.dType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE || b.dType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)
                            {
                                const auto view = views.find(sourceName);
                                if(view != views.end())
                                {
                                    data[id] = DescriptorData2::createData(view->second , b.dType , id , 0);
                                }
                                else
                                {
                                    Image::BaseImage* image = std::get<Image::BaseImage*>(bind);
                                    data[id] = DescriptorData2::createData(image , b.dType , id , 0);
                                }

                            }
                            else if (b.dType == VK_DESCRIPTOR_TYPE_SAMPLER)
                            {
                                Sampler* samp = std::get<Sampler*>(bind);
                                data[id] = DescriptorData2::createData(samp , id , 0);

                            }
                            else if(b.dType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR)
                            {
                                AccelerationStructure* as = std::get<AccelerationStructure*>(bind);
                                data[id] = DescriptorData2::createData(as, id , 0);

                            }
                            else
                            {
                                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("MDLAutoCluster {} : unsupported descriptor type of the source {}" , name , sourceName));
                            }
                        }

                        DescriptorBuffer2::CreateInfo info{};
                        info.context = context;
                        info.data = data;
                        info.layout = dlayouts[0].get();

                        dbuffers[i] = std::make_shared<DescriptorBuffer2>(info);
                    }
                }
            }
            catch(std::exception& e)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to create the descriptors of MDLAutoCluster {} : {}" , name , e.what()));
            }

            return {};
        }
    };
}
}