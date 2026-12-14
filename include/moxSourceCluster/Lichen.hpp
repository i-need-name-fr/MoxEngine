#pragma once

#include <numeric>
#include "../shaderStructures/shaderStructure.h"
#include "MDLAutoCluster.hpp"
#include "../Vulkan/ShaderPipe2/ShaderPipe2.hpp"


namespace mox
{
namespace Source
{
    class Lichen final : public MDL::MDLAutoCluster
    {
    public:

        SetTypicalOperators(Lichen)

        // will add here Allocation function 
        // allocation will be based on amount of free probes 
        // 

        struct CreateInfo
        {

            moxContext2* context;
            uint32_t probeCountPerRow;
            uint32_t buildSize;
        };

        explicit Lichen(const CreateInfo& info , ErrorDataOutput<void> &error) : MDL::MDLAutoCluster(info.context, "Lichen")
        {
            const auto result = _implInit(info);
            if(!result.has_value())
            {
                Destroy();
                error = result;
                return;
            }
        }

        Buffer::pDeviceStaticBuffer probeBuffer{};
        Buffer::pDeviceStaticBuffer requestBuffer{};
        Buffer::pDeviceStaticBuffer generalBuffer{};
        Buffer::pDeviceStaticBuffer freeBuffer{};

        Buffer::pDeviceStaticBuffer hashBuffer{};
        Buffer::pDeviceStaticBuffer indirectBuffer{}; // VkDispatchIndirectCommand of the allocation

        Image::pFrameTarget atlasImage{};

        ~Lichen() noexcept
        {
            Destroy();
        }

    private:

        void Destroy() noexcept
        {
            atlasImage = nullptr;
            probeBuffer = nullptr;
            requestBuffer = nullptr;
            generalBuffer = nullptr;
            freeBuffer = nullptr;
            hashBuffer = nullptr;
            indirectBuffer = nullptr;
        }

        ::Lichen::GeneralInfo general{};
        pShaderPipe2 allocation{};
        pShaderPipe2 selection{};

        ErrorDataOutput<void> _implInit(const CreateInfo& input) noexcept
        {
            try
            {

                VkExtent2D extent = {input.probeCountPerRow * input.buildSize , input.probeCountPerRow * input.buildSize};

                {   
                    ::Lichen::GeneralInfo data{};
                    data.atlasHeight = extent.height;
                    data.atlasWidth = extent.width;
                    data.probeCount = input.probeCountPerRow;
                    data.freeCount = input.probeCountPerRow * input.probeCountPerRow;
                    data.buildSize = input.buildSize;
                    data.requestedCount = 0;

                    general = data;

                    Buffer::DeviceStaticBuffer::CreateInfo info{};
                    info.context =context;
                    info.size = sizeof(::Lichen::GeneralInfo);
                    info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

                    generalBuffer = std::make_shared<Buffer::DeviceStaticBuffer>(info, &data);
                }

                {
                    const uint32_t size = general.probeCount * general.probeCount; // X & Y

                    ::Lichen::Probe probe{};
                    probe.flag = MOX_LICHEN_PROBE_DEAD_FLAG;

                    std::vector<::Lichen::Probe> buffer(size , probe);

                    Buffer::DeviceStaticBuffer::CreateInfo info{};
                    info.context =context;
                    info.size = sizeof(::Lichen::Probe) * size;
                    info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
                    
                    probeBuffer = std::make_shared<Buffer::DeviceStaticBuffer>(info, buffer.data());
                }

                {
                    const uint32_t size = general.probeCount * general.probeCount; // X & Y

                    std::vector<uint32_t> freeList(size);
                    std::iota(freeList.begin() , freeList.end() , 0u); // every probe is free

                    Buffer::DeviceStaticBuffer::CreateInfo info{};
                    info.context =context;
                    info.size = sizeof(uint32_t) * size;
                    info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

                    freeBuffer = std::make_shared<Buffer::DeviceStaticBuffer>(info, freeList.data());

                    std::vector<::Lichen::Shape> requests(size);
                    info.size = sizeof(::Lichen::Shape) * size;
                    requestBuffer = std::make_shared<Buffer::DeviceStaticBuffer>(info, requests.data());
                }

                {
                    Image::FrameTarget::CreateInfo info{};
                    info.imageFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
                    info.imageType = VK_IMAGE_TYPE_2D;
                    info.viewType = VK_IMAGE_VIEW_TYPE_2D;
                    info.imageUsage =VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
                    info.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
                    
                    info.clear.float32[0] = 0.0f;
                    info.clear.float32[1] = 0.0f;
                    info.clear.float32[2] = 0.0f;
                    info.clear.float32[3] = 0.0f;
                    
                    info.layerCount = 1;
                    info.mipMapCount = 1;
                    info.context = context;
                    info.extent = extent;
                    
                    atlasImage = std::make_shared<Image::FrameTarget>(info);
                }

                {

                    const uint32_t size = MOX_LICHEN_HASH_GRID_SIZE * MOX_LICHEN_HASH_GRID_SIZE * MOX_LICHEN_HASH_GRID_SIZE;

                    std::vector<int32_t> buffer(size , -1);

                    Buffer::DeviceStaticBuffer::CreateInfo info{};
                    info.context =context;
                    info.size = sizeof(int32_t) * size;
                    info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

                    hashBuffer = std::make_shared<Buffer::DeviceStaticBuffer>(info, buffer.data());
                }

                {
                    VkDispatchIndirectCommand command{0 , 1 , 1};

                    Buffer::DeviceStaticBuffer::CreateInfo info{};
                    info.context =context;
                    info.size = sizeof(VkDispatchIndirectCommand);
                    info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

                    indirectBuffer = std::make_shared<Buffer::DeviceStaticBuffer>(info, &command);
                }
            }
            catch(std::exception &e)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_FAILED_CREATION , "failed to create Lichen sources");
            }

            {
                const auto result = _implAddSource(probeBuffer.get() , "probeBuffer");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(requestBuffer.get() , "requestBuffer");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(freeBuffer.get() , "freeBuffer");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(generalBuffer.get() , "generalBuffer");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(atlasImage.get() , "atlasImage");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(hashBuffer.get() , "hashBuffer");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(indirectBuffer.get() , "indirectBuffer");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = this->CreateDescriptorBuffer_Layouts();
                MOX_CHECK_RESULT(result)

            }
            return {};
        }

    };

    MOX_DECLARE_PTR_STRUCTURE(Lichen)
}
}