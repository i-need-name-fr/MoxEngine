#pragma once

#include "SourceCluster.hpp"
#include "IndirectExtent.hpp"
#include "../Vulkan/Image/Images.hpp"

namespace mox
{
namespace Source
{
    class CascadeShadow final : public SourceCluster
    {
    public:

        struct TranslateStruct
        {
            Buffer::BufferBase2* sunBuffer;
            Buffer::BufferBase2* generalBuffer;
        };

        inline static const std::string Name = "CascadeShadow";

        Image::pMultiView<MOX_CSM_MAX_CASCADE , Image::ViewPerType::Layer> cascadePool;
        Buffer::pDeviceStaticBuffer cascadeInfos;

        SetTypicalOperators(CascadeShadow)

        explicit CascadeShadow(moxContext2* context) : SourceCluster(context , Name)
        {
            const auto result = _implInit();
            if(!result.has_value())
            {
                engineLogger(result);
                cascadeInfos = nullptr;
                cascadeInfos = nullptr;
                THROW_MESSAGE;
            }
        }

        MOX_NO_DISCARD ErrorDataOutput<std::variant<VkImageMemoryBarrier2 , VkBufferMemoryBarrier2>> requestBarrier(const std::string& name , VkPipelineStageFlags2 const stage , VkAccessFlags2 const access ) noexcept 
        {
            if(name == "cascadePool")
            {
                return cascadePool->translate(access ,stage);
            }
            else
            {
                return SourceCluster::_implAskForBarrier(name , stage , access);
            }
        }

        ~CascadeShadow() noexcept
        {
            cascadeInfos = nullptr;
            cascadeInfos = nullptr;
        }

    private:

        const std::array<float , MOX_CSM_MAX_CASCADE>  heights{158.0f , 175.0f , 230.0f , 120.0f}; // h = distance + 150 m ( the margin for the casters between the sun and the box : they must not be cut by the near plane ) . the last one is the sky cascade : the height above the player
        const std::array<float , MOX_CSM_MAX_CASCADE> distances{8.0f , 25.0f , 80.0f , 100.0f};   // the radius of the box of the cascade , meters

        glm::mat4 _implGetMatrix(const float h , const glm::vec3 sunDir)
        {
            
            const glm::vec3 sunPos = context->user->position - sunDir * h;
            const glm::vec3 up = (std::abs(sunDir.y) < 0.999f) ? glm::vec3(0.0f , 1.0f , 0.0f) : glm::vec3(1.0f , 0.0f , 0.0f);
            const glm::mat4 view = glm::lookAt(sunPos , sunPos + sunDir , up);
            const glm::mat4 proj = glm::ortho(-h, h , -h , h , 0.1f , 300.0f);
            return proj * view;
        }

        MOX_NO_DISCARD ErrorDataOutput<void>  _implInit() noexcept
        {
            try
            {
                {
                    Image::MultiView<MOX_CSM_MAX_CASCADE , Image::ViewPerType::Layer>::CreateInfo info{};
                    info.imageFormat = VK_FORMAT_D32_SFLOAT;
                    info.imageType = VK_IMAGE_TYPE_2D;
                    info.imageUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
                    info.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
                    info.extent = {MOX_CSM_RESOLUTION , MOX_CSM_RESOLUTION};
                    info.aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
                    info.context = context;

                    info.clear.float32[0] = 1.0f;
                    info.clear.float32[1] = 1.0f;
                    info.clear.float32[2] = 1.0f;
                    info.clear.float32[3] = 1.0f;

                    cascadePool = std::make_shared<Image::MultiView<MOX_CSM_MAX_CASCADE , Image::ViewPerType::Layer>>(info);
                }

                {
                    std::vector<::CSM::CascadeInfo> infos(MOX_CSM_MAX_CASCADE);
                    for(std::uint32_t id = 0 ; id < MOX_CSM_MAX_CASCADE ; id++)
                    {
                        ::CSM::CascadeInfo info{};
                        info.distance = distances[id];
                        info.index = id;
                        info.height = heights[id];
                        infos[id] = info;
                    }

                    Buffer::DeviceStaticBuffer::CreateInfo info{};
                    info.context = context;
                    info.size = sizeof(::CSM::CascadeInfo) * infos.size();
                    info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

                    cascadeInfos = std::make_shared<Buffer::DeviceStaticBuffer>(info , infos.data()); 
                }

                {
                    std::vector<DescriptorLayoutData> data(2);
                    data[0] = {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1};
                    data[1] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 1};

                    DescriptorLayout::CreateInfo info{};
                    info.context = context;
                    info.data = data;
                    info.pNext = nullptr;
                    info.stage = VK_SHADER_STAGE_ALL;
                    info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;

                    dlayouts.push_back(std::make_shared<DescriptorLayout>(info));
                }

                {
                    std::vector<DescriptorData2> data(2);
                    // the view of the WHOLE array : createData( image ) takes ViewAt( 0 ) = the view of the layer 0 only , the cascades 1 .. 3 would read nothing
                    data[0] = DescriptorData2::createData(cascadePool->fullView , VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE , 0 , 0);
                    data[1] = DescriptorData2::createData(cascadeInfos.get(), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 1 , 0);

                    DescriptorBuffer2::CreateInfo info{};
                    info.context = context;
                    info.data = data;
                    info.layout = dlayouts[0].get();

                    dbuffers.push_back(std::make_shared<DescriptorBuffer2>(info));
                }

                {
                    const auto pool = _implAddSource(static_cast<Image::BaseImage*>(cascadePool.get()) , "cascadePool");
                    if(!pool.has_value()) return pool;
                    const auto infos = _implAddSource(static_cast<Buffer::BufferBase2*>(cascadeInfos.get()) , "cascadeInfos");
                    if(!infos.has_value()) return infos;
                }

                containsPingPong = false;
            }
            catch(std::exception& e)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , "failed to create Source for CSM");
            }
            return {};
        }
    };
}
}
