#pragma once

#include "../shaderStructures/shaderStructure.h"
#include "../Vulkan/Sampler/Sampler.hpp"
#include "../Vulkan/Image/Images.hpp"
#include "../Vulkan/Image/Images.hpp"
#include "MDLAutoCluster.hpp"

namespace mox
{
namespace Source
{

    class AtmoScat final : public mox::MDL::MDLAutoCluster
    {
    public:

        AtmoScat() = delete;

        static constexpr uint32_t transmissionWidth  = 512;
        static constexpr uint32_t transmissionHeight = 256;

        static constexpr uint32_t multiScatterWidth  = 256;
        static constexpr uint32_t multiScatterHeight = 128;

        static constexpr uint32_t skyViewWidth  = 768;
        static constexpr uint32_t skyViewHeight = 432;

        static constexpr uint32_t skyboxResolution = 1024;

        static constexpr uint32_t iblResolution = 32;

        static constexpr uint32_t starSkyboxResolution = 1024;
        inline static const std::string starSkyboxPath = "../textures/skybox_stars.png";

        Image::pFrameTarget transmissionLUT{nullptr};
        Image::pFrameTarget multiscatterLUT{nullptr};
        Image::pFrameTarget skyViewLUT{nullptr};

        Image::pSkybox skybox{nullptr};
        Image::pSkybox IBL{nullptr};
        Image::pSkybox StarSkybox{nullptr};

        Buffer::pDeviceReadableBuffer skyBuffer{nullptr};

        inline static const std::string Name = "AtmoScat";

        explicit AtmoScat(moxContext2* context) __attribute__((nonnull)) : mox::MDL::MDLAutoCluster(context , Name) 
        {
            {
                const auto result = checkRequirements(VkReqTypeLogicalDevice | VkReqTypePhysicalDevice | VkReqTypeQueueManager , context);
                [[unlikely]] if(!result.has_value())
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

        ~AtmoScat() noexcept
        {
            processDelete();
        }

    private:


        pSampler clampSampler{nullptr};

        void processDelete() noexcept override
        {
            SourceCluster::processDelete();

            transmissionLUT = nullptr;
            multiscatterLUT = nullptr;
            skyViewLUT = nullptr;
            skybox = nullptr;
            IBL = nullptr;
            StarSkybox = nullptr;
            skyBuffer = nullptr;
            clampSampler = nullptr;
        }

        MOX_NO_DISCARD Image::pFrameTarget _implCreateLUT(const uint32_t width , const uint32_t height) const
        {
            Image::FrameTarget::CreateInfo info{};
            info.context = context;
            info.imageFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
            info.imageUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            info.extent = {width , height};
            info.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
            info.viewType = VK_IMAGE_VIEW_TYPE_2D;
            info.imageType = VK_IMAGE_TYPE_2D;
            info.layerCount = 1;
            info.mipMapCount = 1;
            info.clear.float32[0] = 0.0f;
            info.clear.float32[1] = 0.0f;
            info.clear.float32[2] = 0.0f;
            info.clear.float32[3] = 0.0f;

            return std::make_shared<Image::FrameTarget>(info);
        }

        MOX_NO_DISCARD Image::pSkybox _implCreateCube(const uint32_t resolution) const
        {
            Image::Skybox::CreateInfo info{};
            info.context = context;
            info.isTexture = false;
            info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            info.extent = {resolution , resolution};
            info.resolution = resolution;

            return std::make_shared<Image::Skybox>(info);
        }

        MOX_NO_DISCARD Image::pSkybox _implLoadCube(const std::string& path , const uint32_t resolution) const
        {
            Image::Skybox::CreateInfo info{};
            info.context = context;
            info.isTexture = true;
            info.path = path;
            info.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
            info.extent = {resolution , resolution};
            info.resolution = resolution;

            return std::make_shared<Image::Skybox>(info);
        }

        MOX_NO_DISCARD ErrorDataOutput<void> _implInit() noexcept
        {
            try
            {
                // the sky settings : a high sun by default , so the first frame is not black before the CPU writes the real values
                {
                    Buffer::DeviceReadableBuffer::CreateInfo info{};
                    info.context = context;
                    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
                    info.size = sizeof(SkyViewData);

                    SkyViewData sky{};
                    sky.cameraHeight = 1.0f;
                    sky.sunCosZenith = 0.8f;
                    sky.sunCosAzimuth = 1.0f;
                    sky.sunSinAzimuth = 0.0f;
                    skyBuffer = std::make_shared<Buffer::DeviceReadableBuffer>(info , &sky);
                }

                transmissionLUT = _implCreateLUT(transmissionWidth , transmissionHeight);
                multiscatterLUT = _implCreateLUT(multiScatterWidth , multiScatterHeight);
                skyViewLUT = _implCreateLUT(skyViewWidth , skyViewHeight);

                skybox = _implCreateCube(skyboxResolution);
                IBL = _implCreateCube(iblResolution);
                StarSkybox = _implLoadCube(starSkyboxPath , starSkyboxResolution);

                // the lookups of the LUTs and of the cube : linear , clamp to edge
                {
                    Sampler::CreateInfo info{};
                    info.context = context;
                    info.linearClampSampler = true;
                    clampSampler = std::make_shared<Sampler>(info);
                }

                if(!skybox->storageView || !IBL->storageView)
                {
                    return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_FAILED_CREATION , "failed to create AtmoScat , since a cube has no storageView ( it needs VK_IMAGE_USAGE_STORAGE_BIT )"});
                }

                // the sources : the names of the HLSL variables ( the barrier is made for the whole image )
                {
                    const auto result = _implAddSource(transmissionLUT.get() , "transmissionLUT");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(multiscatterLUT.get() , "multiscatterLUT");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(skyViewLUT.get() , "skyViewLUT");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(skybox.get() , "skybox");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(IBL.get() , "IBL");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(skyBuffer.get() , "skyBuffer");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(clampSampler.get() , "acSamp");
                    MOX_CHECK_RESULT(result)
                }

                // the same images under the second name of the shader : the storage one and the sampled one
                {
                    const auto result = _implAddSource(skybox.get() , "RWSkybox");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(IBL.get() , "RWIBL");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(transmissionLUT.get() , "txTransmissionLUT");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(multiscatterLUT.get() , "txMultiScatterLUT");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(skyViewLUT.get() , "txSkyViewLUT");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource(StarSkybox.get() , "StarSkybox");
                    MOX_CHECK_RESULT(result)
                }

                _implUseView("StarSkybox" , StarSkybox->view);
                _implUseView("RWSkybox" , skybox->storageView);
                _implUseView("skybox" , skybox->view);
                _implUseView("RWIBL" , IBL->storageView);
                _implUseView("IBL" , IBL->view);

                {
                    const auto result = CreateDescriptorBuffer_Layouts();
                    MOX_CHECK_RESULT(result)
                }
            }
            catch(std::exception& e)
            {
                return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_FAILED_CREATION , "failed to create AtmoScat ( the LUTs , the cubes , the sampler or the descriptor set )"});
            }

            return {};
        }
    };

    MOX_DECLARE_PTR_STRUCTURE(AtmoScat)
}
}
