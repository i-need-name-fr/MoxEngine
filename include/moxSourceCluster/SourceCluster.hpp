#pragma once

#include "../Vulkan/DescriptorBuffer2/DescriptorBuffer2.hpp"
#include "../Vulkan/DescriptorLayout/DescriptorLayout.hpp"
#include <any>
#include "../Vulkan/Image/Images.hpp"
#include <functional>
#include <typeindex>
// general idea of that class for NodePass to get dlayout and dbuffers if it uses not only General one 

namespace mox
{

    // an attachment with PING_PONG_REQUIRED: 1 is written in the .mox file only once ( positionImage ) , but in the sources there are always TWO of them : positionImage_0 and positionImage_1
    // NodePass and the one who fills the sources have to use this function , so the names always match
    inline std::string moxPingPongName(const std::string& baseName , const uint32_t index) noexcept
    {
        return baseName + "_" + std::to_string(index);
    }

    // which of the two resources ( _0 or _1 ) an attachment uses in the frame with the parity frameParity ( frameIndex % 2 )
    // pingPongCurrent is PING_PONG_CURRENT from the .mox file : 1 is the "next" one = the one which is written in this frame , 0 is the "prev" one = the other one
    // the barriers , the descriptor buffers of NodePass and the descriptor buffers of a SourceCluster HAVE to use only this function
    inline uint32_t moxPingPongIndex(const uint32_t frameParity , const uint32_t pingPongCurrent) noexcept
    {
        return (frameParity + 1u + pingPongCurrent) % 2u;
    }

    using moxPingPongFrameTarget = std::array<Image::pFrameTarget , 2>;
    using moxPingPongSkybox = std::array<Image::pSkybox , 2>;
    using moxPingPongTexture = std::array<Image::pTexture , 2>;
    using moxPingPongBufferBase2 = std::array<Buffer::BufferBase2* , 2>;

    // everything that a SourceCluster holds : a buffer , an image ( Texture , Skybox , FrameTarget , MultiView ) , a TLAS and a sampler
    using moxSource = std::variant<Buffer::BufferBase2* , Image::BaseImage* , AccelerationStructure* , Sampler*>;

    struct moxSourceFunction
    {
        std::type_index key{typeid(void)};
        std::any function{};
    };

    class SourceCluster
    {
    public:
        
        using InitializeFunction = std::function<std::shared_ptr<SourceCluster>(moxContext2*)>;

        // no copy and no move : the cluster keeps raw pointers to the resources of its heirs , a moved cluster would point into the dead object
        SetTypicalOperators(SourceCluster)
        SourceCluster(SourceCluster&& input) = delete;
        SourceCluster& operator=(SourceCluster&& input) = delete;

        explicit SourceCluster(const std::string& name)
        {
            this->name = name;
        }

        MOX_NO_DISCARD virtual const bool containsParameters() const noexcept
        {
            return false;
        }

        MOX_NO_DISCARD ErrorDataOutput<Buffer::BufferBase2*> getIndirectBuffer(const std::string& name) const noexcept
        {
            const auto it = indirectBuffers.find(name);
            if(it == indirectBuffers.end())
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_FAILED , std::format("failed to find indirect buffer named -> {}, in the Source cluster -> {}", name, this->name));
            }

            return it->second;
        }

        MOX_NO_DISCARD virtual DescriptorBuffer2* requestBuffer() const noexcept
        {
            return _implRequestDSBuffer();
        }

        MOX_NO_DISCARD virtual ErrorDataOutput<void*> getRawParameter(const std::string& name) const noexcept 
        {
            MOX_RETURN_ERROR(MOX_ERROR_TYPE_FAILED , "Source cluster cannot provide the parameter");
        }

        MOX_NO_DISCARD virtual DescriptorLayout* requestLayout() const noexcept
        {
            return _implRequestDSLayout();
        }

        MOX_NO_DISCARD ErrorDataOutput<std::variant<VkImageMemoryBarrier2 , VkBufferMemoryBarrier2>> requestBarrier(const std::string& name , VkPipelineStageFlags2 const stage , VkAccessFlags2 const access ) noexcept
        {
            return _implAskForBarrier(name , stage , access);
        }

        MOX_NO_DISCARD ErrorDataOutput<moxSource> requestRawSource(const std::string& name) noexcept
        {
            const auto it = sources.find(name);
            if(it == sources.end())
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to find the source in Source Cluster , name -> {}" , name));
            }

            return it->second;
        }   

        MOX_NO_DISCARD ErrorDataOutput<std::variant<VkImageMemoryBarrier2 , VkBufferMemoryBarrier2>> requestBarrierType(const std::string& name) noexcept
        {
            return _implGetBarrierType(name);
        }

        const bool contains(const std::string name) const noexcept
        {
            return sources.contains(name);
        }

        // FunctionType should be a std::function<> 
        template<typename FunctionType>
        ErrorDataOutput<FunctionType> requestFunction(const std::string name)
        {
            const auto it = functions.find(name);
            if(it == functions.end())
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to find relative function , function name -> {}" , name));
            }

            const auto data = it->second;
            if(data.key != typeid(FunctionType))
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("requested function has a different type  , Function name -> {}", name));
            }
            return std::any_cast<FunctionType>(data.function);
        }

        const std::string requestName() const noexcept {return this->name;}

        // T is one of the pointers of moxSource : Image::BaseImage* , Buffer::BufferBase2* , AccelerationStructure* , Sampler*
        template<typename T>
        requires std::is_same_v<T , Image::BaseImage*> || std::is_same_v<T , Buffer::BufferBase2*> || std::is_same_v<T , AccelerationStructure*> || std::is_same_v<T , Sampler*>
        ErrorDataOutput<T> requestStructure(const std::string& name) noexcept
        {
            const auto it = sources.find(name);
            if(it == sources.end())
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to find the {}" , name));
            }

            const T* data = std::get_if<T>(&it->second);
            if(!data) MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to requestStructure , since the type isnt the same , name -> {}" , name));
            return *data;
        }

        MOX_NO_DISCARD ErrorDataOutput<std::variant<VkImageMemoryBarrier2 , VkBufferMemoryBarrier2>> translateUndefined(const std::string& name , const VkAccessFlags2 access , const VkPipelineStageFlags2 stage) noexcept
        {
            return _implTranslateUndefined(name , access , stage);
        }

        MOX_NO_DISCARD ErrorDataOutput<void> cleanImage(VkCommandBuffer& cmd , const std::string& name , const VkAccessFlags2 access , const VkPipelineStageFlags2 stage) noexcept
        {
            return _implCleanSource(cmd , name , access , stage);
        }

        virtual ~SourceCluster() noexcept
        {
            processDelete();
        }

    protected:

        // only the heirs can create it ( SourceBuffers and so on ) , the default constructor is deleted by SetTypicalOperators
        explicit SourceCluster(moxContext2* context , const std::string& name) noexcept __attribute__((nonnull))
        {
            this->context = context;
            this->name = name;
        }

        virtual void processDelete() noexcept
        {
            dbuffers = {};
            dlayouts = {};
            sources = {};
            context = nullptr;
            indirectBuffers = {};
            functions.clear();
        }

        // the image and the buffer of a name : a nullptr is an error , a sampler and a TLAS have no barrier
        [[nodiscard]] ErrorDataOutput<Image::BaseImage*> _implFindImage(const std::string& name) const noexcept
        {
            const auto it = sources.find(name);
            if(it == sources.end()) return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to find the source in SourceCluster , name -> {}" , name)});

            const auto* image = std::get_if<Image::BaseImage*>(&it->second);
            if(!image) return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("the source is not an image , name -> {}" , name)});
            if(!*image) return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("the image is nullptr in SourceCluster , name -> {}" , name)});
            return *image;
        }

        // the barrier of an image or of a buffer ( the type of the barrier says what it is )
        MOX_NO_DISCARD virtual ErrorDataOutput<std::variant<VkImageMemoryBarrier2 , VkBufferMemoryBarrier2>> _implAskForBarrier(const std::string& name , VkPipelineStageFlags2 const stage , VkAccessFlags2 const access) noexcept
        {
            const auto it = sources.find(name);
            if(it == sources.end()) return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to create Barrier for whatever this is , name -> {}" , name)});

            if(const auto* image = std::get_if<Image::BaseImage*>(&it->second))
            {
                if(!*image) return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to create barrier for an image in SourceCluster , since the image is nullptr , name -> {}", name)});
                return (*image)->translate(access , stage);
            }

            if(const auto* buffer = std::get_if<Buffer::BufferBase2*>(&it->second))
            {
                if(!*buffer) return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to create barrier for a buffer in SourceCluster , since the buffer is nullptr , name -> {}", name)});
                return (*buffer)->translateBuffer(access , stage);
            }

            return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to create barrier , the source has no barrier ( a sampler or a TLAS ) , name -> {}", name)});
        }

        // only the type : an image or a buffer ( an empty barrier of the right type )
        MOX_NO_DISCARD virtual ErrorDataOutput<std::variant<VkImageMemoryBarrier2 , VkBufferMemoryBarrier2>> _implGetBarrierType(const std::string& name) noexcept
        {
            const auto it = sources.find(name);
            if(it == sources.end()) return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to create Barrier for whatever this is , name -> {}" , name)});

            if(const auto* image = std::get_if<Image::BaseImage*>(&it->second))
            {
                if(!*image) return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to get the barrier type of an image in SourceCluster , since the image is nullptr , name -> {}", name)});
                return VkImageMemoryBarrier2{};
            }

            if(const auto* buffer = std::get_if<Buffer::BufferBase2*>(&it->second))
            {
                if(!*buffer) return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to get the barrier type of a buffer in SourceCluster , since the buffer is nullptr , name -> {}", name)});
                return VkBufferMemoryBarrier2{};
            }

            return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to get the barrier type , the source has no barrier ( a sampler or a TLAS ) , name -> {}", name)});
        }

        moxContext2* context{};
        uint8_t containsPingPong = false;
        std::vector<pDescriptorBuffer2> dbuffers{}; 
        std::vector<pDescriptorLayout> dlayouts{};
        std::unordered_map<std::string , moxSource> sources{};
        std::unordered_map<std::string , moxSourceFunction> functions{};
        std::unordered_map<std::string , Buffer::BufferBase2*> indirectBuffers{};
        std::string name{};

        // since the SourceCluster might have multiple ping pongs , we assume that there are only 2 , since i usually make only 2 , thats why its called Pingpong
        MOX_NO_DISCARD virtual DescriptorBuffer2* _implRequestDSBuffer() const noexcept
        {   
            if(dbuffers.empty()) return nullptr;

            if(containsPingPong)
            {
                const uint32_t id = context->sc->frameIndex % 2;
                return dbuffers[id].get();
            }
            else
            {
                return dbuffers[0].get();
            }
        }

        MOX_NO_DISCARD virtual DescriptorLayout* _implRequestDSLayout() const noexcept
        {   
            if(dlayouts.empty()) return nullptr;

            return dlayouts[0].get();
        }

        // one source : a buffer , an image ( the heirs of BaseImage : Texture , Skybox , FrameTarget , MultiView ) , a TLAS or a sampler
        MOX_NO_DISCARD virtual ErrorDataOutput<void> _implAddSource(Buffer::BufferBase2* source , const std::string name) noexcept __attribute__((nonnull))
        {
            if(sources.contains(name)) return {};
            sources.insert({name , source});
            return {};
        }

        MOX_NO_DISCARD virtual ErrorDataOutput<void> _implAddSource(Image::BaseImage* source , const std::string name) noexcept __attribute__((nonnull))
        {
            if(sources.contains(name)) return {};
            sources.insert({name , source});
            return {};
        }

        MOX_NO_DISCARD virtual ErrorDataOutput<void> _implAddSource(AccelerationStructure* source , const std::string name) noexcept __attribute__((nonnull))
        {
            if(sources.contains(name)) return {};
            sources.insert({name , source});
            return {};
        }

        MOX_NO_DISCARD virtual ErrorDataOutput<void> _implAddSource(Sampler* source , const std::string name) noexcept __attribute__((nonnull))
        {
            if(sources.contains(name)) return {};
            sources.insert({name , source});
            return {};
        }

        // two images of a ping pong : name_0 and name_1
        template<typename ImageType>
        requires std::is_base_of_v<Image::BaseImage , ImageType>
        MOX_NO_DISCARD ErrorDataOutput<void> _implAddSource(std::array<std::shared_ptr<ImageType> , 2> source , const std::string name) noexcept
        {
            {
                const auto result = _implAddSource(static_cast<Image::BaseImage*>(source[0].get()) , name + "_0");
                if(!result.has_value()) return result;
            }

            {
                const auto result = _implAddSource(static_cast<Image::BaseImage*>(source[1].get()) , name + "_1");
                if(!result.has_value()) return result;
            }
            return {};
        }

        MOX_NO_DISCARD virtual ErrorDataOutput<void> _implAddSource(moxPingPongBufferBase2 source , const std::string name) noexcept
        {
            {
                const auto result = _implAddSource(source[0] , name + "_0");
                if(!result.has_value()) return result;
            }

            {
                const auto result = _implAddSource(source[1] , name + "_1");
                if(!result.has_value()) return result;
            }
            return {};
        }

        template<typename Sig>
        MOX_NO_DISCARD ErrorDataOutput<void>_implAddFunction(std::function<Sig> function , const std::string& name) noexcept 
        {
            moxSourceFunction data{};
            data.function = function;
            data.key = typeid(std::function<Sig>);
            functions.insert_or_assign(name,std::move(data));
            return {};
        }

        // the image is cleared and the closing barrier is recorded here too ( requestClean returns it ) , a buffer is filled with 0
        MOX_NO_DISCARD ErrorDataOutput<void> _implCleanSource(VkCommandBuffer& cmd , const std::string &name ,const  VkAccessFlags2 access , VkPipelineStageFlags2 const stage ) noexcept
        {
            const auto it = sources.find(name);
            if(it == sources.end()) return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to clean the source , it doesnt exist , name -> {}" , name)});

            if(const auto* image = std::get_if<Image::BaseImage*>(&it->second))
            {
                if(!*image) return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to clean the image in SourceCluster , since the image is nullptr , name -> {}", name)});

                auto barrier = (*image)->requestClean(cmd , access , stage);
                const auto dep = TypicalDependency<1>(&barrier);
                vkCmdPipelineBarrier2(cmd , &dep);
                return {};
            }

            if(const auto* buffer = std::get_if<Buffer::BufferBase2*>(&it->second))
            {
                if(!*buffer) return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to clean the buffer in SourceCluster , since the buffer is nullptr , name -> {}", name)});

                (*buffer)->fillBufferAuto(cmd , stage , access);
                return {};
            }

            return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to clean the source , it is not an image or a buffer ( a sampler or a TLAS ) , name -> {}", name)});
        }

        MOX_NO_DISCARD ErrorDataOutput<std::variant<VkImageMemoryBarrier2 , VkBufferMemoryBarrier2>> _implTranslateUndefined(const std::string& name , VkAccessFlags2 access , VkPipelineStageFlags2 const stage ) noexcept
        {
            const auto it = sources.find(name);
            if(it == sources.end()) return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to create the undefined barrier , the source doesnt exist , name -> {}" , name)});

            if(const auto* image = std::get_if<Image::BaseImage*>(&it->second))
            {
                if(!*image) return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to create the undefined barrier for an image in SourceCluster , since the image is nullptr , name -> {}", name)});
                return (*image)->translateUndefined(access , stage);
            }

            if(const auto* buffer = std::get_if<Buffer::BufferBase2*>(&it->second))
            {
                if(!*buffer) return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to create the undefined barrier for a buffer in SourceCluster , since the buffer is nullptr , name -> {}", name)});
                return (*buffer)->translateBuffer(access , stage);
            }

            return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to create the undefined barrier , the source has no barrier ( a sampler or a TLAS ) , name -> {}", name)});
        }

        MOX_NO_DISCARD ErrorDataOutput<void> _implAddIndirectBuffer(const std::string& name , Buffer::BufferBase2* buffer) noexcept
        {

            [[unlikely]] if(name.empty())
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_FAILED , std::format("failed to add indirect buffer to Source cluster named -> {} , since the name of buffer is undefined" , this->name));
            }

            if(!buffer)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_FAILED , std::format("failed to add indirect buffer to Source cluster named -> {} , since the buffer is nullptr" , this->name));
            }

            {
                const auto it = indirectBuffers.find(name);
                if(it != indirectBuffers.end())
                {
                    if(it->second != buffer)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_FAILED , std::format("failed to add indirect buffer to Source cluster named -> {} , since the buffer named -> {} , is already in the list , and not the same as the provided one", this->name , name));
                    }   
                    else
                    {
                        return {};
                    }
                }
            }

            indirectBuffers.insert({name , buffer});

            return {};
        }

    };


    MOX_DECLARE_PTR_STRUCTURE(SourceCluster)
}