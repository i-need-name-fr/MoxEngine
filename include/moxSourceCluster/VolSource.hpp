#pragma once

#include "../shaderStructures/shaderStructure.h"
#include "MDLAutoCluster.hpp"
#include "../SourceRegister/SourceRegister.hpp"

namespace mox
{
namespace Source
{
    /*

    */

    class VolSource final : public mox::MDL::MDLAutoCluster
    {
    public:

        VolSource() = delete;

        static constexpr uint32_t screenDivisor = 8;
        static constexpr uint32_t layerCount = 96;

        using FogImage = Image::MultiView<layerCount , Image::ViewPerType::Layer>;

        Buffer::pDeviceReadableBuffer fogBuffer{nullptr};
        std::array<std::shared_ptr<FogImage> , 2> fogImage{};

        // RSV reservoirs : one per pixel of the DIRECT resolution ( not the froxel one , not the indirect one ) , ping-pong CURRENT / PREV
        std::array<Buffer::pDeviceStaticBuffer , 2> reservoirBuffers{};

        MOX_NO_DISCARD VkImageMemoryBarrier2 requestFogBarrier(const VkPipelineStageFlags2 stage , const VkAccessFlags2 access , const uint32_t count , const uint32_t layerIndex) noexcept
        {
            return fogImage[0]->translateSlices(access , stage , count , layerIndex);
        }

        VkExtent2D extent{};

        inline static const std::string Name = "VolSource";

        explicit VolSource(moxContext2* context) : mox::MDL::MDLAutoCluster(context , Name)
        {
            {
                const auto result = checkRequirements(VkReqTypeLogicalDevice | VkReqTypePhysicalDevice | VkReqTypeQueueManager | VkReqTypeSwapchain , context);
                if(!result.has_value())
                {
                    engineLogger(&result.error());
                    THROW_MESSAGE;
                }
            }

            const auto result = _implInit();
            if(!result.has_value())
            {
                engineLogger(&result.error());
                processDelete();
                THROW_MESSAGE;
            }
        }

        ~VolSource() noexcept
        {
            processDelete();
        }

    private:

        void processDelete() noexcept override
        {
            fogBuffer = nullptr;
            fogImage[0] = nullptr;
            fogImage[1] = nullptr;
            reservoirBuffers[0] = nullptr;
            reservoirBuffers[1] = nullptr;
            SourceCluster::processDelete();
        }

        MOX_NO_DISCARD ErrorDataOutput<void> _implInit() noexcept
        {
            try
            {
                extent = {std::max(1u , context->getResolutionExtent().width / screenDivisor) , std::max(1u , context->getResolutionExtent().height / screenDivisor)};

                {
                    Buffer::DeviceReadableBuffer::CreateInfo info{};
                    info.context = context;
                    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
                    info.size = sizeof(FogVolume);

                    FogVolume fog{};
                    fog.gridSize = static_cast<float>(layerCount);
                    fogBuffer = std::make_shared<Buffer::DeviceReadableBuffer>(info , &fog);
                }

                // the froxel volume : one image , a 2D array
                {
                    FogImage::CreateInfo info{};
                    info.context = context;
                    info.imageFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
                    info.imageUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
                    info.extent = extent;
                    info.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
                    info.viewType = VK_IMAGE_VIEW_TYPE_2D;
                    info.imageType = VK_IMAGE_TYPE_2D;
                    info.clear.float32[0] = 0.0f;
                    info.clear.float32[1] = 0.0f;
                    info.clear.float32[2] = 0.0f;
                    info.clear.float32[3] = 0.0f;

                    fogImage[0] = std::make_shared<FogImage>(info);
                    fogImage[1] = std::make_shared<FogImage>(info);
                }

                // RSV : a reservoir per pixel of the direct resolution , zero = not valid , M = 0
                {
                    const VkExtent2D direct = context->getResolutionExtent();
                    std::vector<ReservoirRSV> zero(static_cast<std::size_t>(direct.width) * direct.height , ReservoirRSV{});

                    Buffer::DeviceStaticBuffer::CreateInfo info{};
                    info.context = context;
                    info.size = sizeof(ReservoirRSV) * zero.size();
                    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;

                    reservoirBuffers[0] = std::make_shared<Buffer::DeviceStaticBuffer>(info , zero.data());
                    reservoirBuffers[1] = std::make_shared<Buffer::DeviceStaticBuffer>(info , zero.data());
                }

                {
                    const auto result = _implAddSource(fogBuffer.get() , "fogBuffer");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource({reservoirBuffers[0].get() , reservoirBuffers[1].get()} , "RSVBuffer");
                    MOX_CHECK_RESULT(result)
                }

                for(uint32_t index = 0 ; index < 2 ; index++)
                {
                    for(const char* base : {"txFogImageArray" , "RWFogImageArray" , "txFogHistory"})
                    {
                        const auto result = _implAddSource(fogImage[index].get() , moxPingPongName(base , index));
                        MOX_CHECK_RESULT(result)
                    }
                }

                // all the layers , not only the layer 0
                for(uint32_t index = 0 ; index < 2 ; index++)
                {
                    for(const char* base : {"txFogImageArray" , "RWFogImageArray" , "txFogHistory"})
                    {
                        _implUseView(moxPingPongName(base , index) , fogImage[index]->fullView);
                    }
                }

                {
                    const auto result = CreateDescriptorBuffer_Layouts();
                    MOX_CHECK_RESULT(result)
                }
            }
            catch(std::exception& e)
            {
                return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_FAILED_CREATION , "failed to create VolSource ( the fog buffer , the froxel volume or the descriptor set )"});
            }

            return {};
        }
    };

    MOX_REGISTRATE_SOURCE_CLUSTER(VolSource)
    MOX_DECLARE_PTR_STRUCTURE(VolSource)
}
}
