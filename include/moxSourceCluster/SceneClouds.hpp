#pragma once


#include "MDLAutoCluster.hpp"
#include "../SourceRegister/SourceRegister.hpp"
#include "../Vulkan/Image/Texture3D.hpp"

namespace mox
{
namespace Source
{
    class SceneClouds final : public MDL::MDLAutoCluster
    {
    public:

        inline static const std::string Name = "SceneClouds";
        // update weather
        inline static const std::string FunctionName = "__MOX_SCENE_CLOUDS_UPDATE_WEATHER";
        using FunctionType = std::function<void(VkCommandBuffer&)>;

        explicit SceneClouds(moxContext2* context) : MDL::MDLAutoCluster(context, Name)
        {
            const auto result = _implInit();
            if(!result.has_value())
            {
                engineLogger(result);
                Destroy();
                THROW_MESSAGE;
            }
        }   

        SetTypicalOperators(SceneClouds);

        // data buffer , constants for example 
        Buffer::pDeviceReadableBuffer generalBuffer{};
        Image::pFrameTarget weatherImage{};
        Image::pFrameTarget cloudShadowImage{};
        Image::pTexture3D baseNoiseImage{};
        Image::pTexture3D detailedNoiseImage{};
        pSampler sampler{};

        // BaseNoiseTexture
        // detailedNoiseTexture

        ~SceneClouds() noexcept
        {
            Destroy();
        }

    private:

        void Destroy() noexcept
        {
            generalBuffer = nullptr;
            weatherImage = nullptr;
            cloudShadowImage = nullptr;
            baseNoiseImage = nullptr;
            detailedNoiseImage = nullptr;
        }

        ErrorDataOutput<void> _implInit()
        {

            try
            {

                {
                    // first will be the buffer
                    Buffer::DeviceReadableBuffer::CreateInfo info{};
                    info.context = context;
                    info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
                    info.size = sizeof(CloudInfo);

                    CloudInfo data{};
                    data.cloudMinHeight = 1500.0f;
                    data.cloudMaxHeight = 4000.0f;
                    data.coverage = 0.5f;
                    data.density = 0.05f;
                    data.shapeScale = 8000.0f;
                    data.detailScale = 1000.0f;
                    data.weatherScale = 40000.0f;
                    data.detailStrength = 0.3f;
                    data.windDirection = {1.0f , 0.0f};
                    data.windSpeed = 20.0f;
                    data.anisotropy = 0.6f;
                    data.viewSteps = 64;
                    data.lightSteps = 6;
                    data.maxDistance = 50000.0f;
                    generalBuffer = std::make_shared<Buffer::DeviceReadableBuffer>(info , &data);
                }

                {
                    Image::FrameTarget::CreateInfo info{};
                    info.context = context;
                    info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
                    info.imageType = VK_IMAGE_TYPE_2D;
                    info.viewType = VK_IMAGE_VIEW_TYPE_2D;
                    info.aspect = VK_IMAGE_ASPECT_COLOR_BIT;

                    info.clear.float32[0] = 0.0f;
                    info.clear.float32[1] = 0.0f;
                    info.clear.float32[2] = 0.0f;
                    info.clear.float32[3] = 0.0f;

                    info.layerCount = 1;
                    info.mipMapCount = 1;
                    info.imageFormat = VK_FORMAT_R8G8B8A8_UNORM;
                    info.extent = {512 , 512};

                    weatherImage = std::make_shared<Image::FrameTarget>(info);

                    // the transmittance of the clouds towards the sun : 1 = no shadow
                    info.imageFormat = VK_FORMAT_R16_SFLOAT;
                    info.clear.float32[0] = 1.0f;

                    cloudShadowImage = std::make_shared<Image::FrameTarget>(info);
                }

                {
                    const auto result = getParameter("BaseNoiseTexture");
                    MOX_CHECK_RESULT(result)

                    const auto& data = result.value();
                    [[unlikely]] if(data.type != MDL::MVEParameterType::String)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_FAILED_CREATION , std::format("failed to create SceneClouds , since the parameter isnt string "));
                    }

                    Image::Texture3D::CreateInfo info{};
                    info.context = context;
                    info.path = data.sValue;

                    baseNoiseImage = std::make_shared<Image::Texture3D>(info);
                }

                {
                    const auto result = getParameter("detailedNoiseTexture");
                    MOX_CHECK_RESULT(result)

                    const auto& data = result.value();
                    [[unlikely]] if(data.type != MDL::MVEParameterType::String)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_FAILED_CREATION , std::format("failed to create SceneClouds , since the parameter isnt string "));
                    }

                    Image::Texture3D::CreateInfo info{};
                    info.context = context;
                    info.path = data.sValue;

                    detailedNoiseImage = std::make_shared<Image::Texture3D>(info);
                }

                {
                    Sampler::CreateInfo info{};
                    info.context = context;
                    info.textureSampler = false;
                    info.requiredTypicalSampler = true;
                    info.requiredComparingSampler = false;
                    info.borderColorIsWhite = false;
                    info.requiredRepeats = true;

                    sampler = std::make_shared<Sampler>(info);
                }
            }
            catch(std::exception &e)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_FAILED , "failed to create SceneClouds");
            }

            {
                const auto result = _implAddSource(generalBuffer.get() , "generalBuffer");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(weatherImage.get() , "weatherImage");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(baseNoiseImage.get() , "baseNoiseImage");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(detailedNoiseImage.get() , "detailedNoiseImage");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(cloudShadowImage.get() , "cloudShadowImage");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(sampler.get() , "cloudSampler");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = CreateDescriptorBuffer_Layouts();
                MOX_CHECK_RESULT(result)
            }

            return {};
        }

    };

    MOX_REGISTRATE_SOURCE_CLUSTER(SceneClouds);
}
}