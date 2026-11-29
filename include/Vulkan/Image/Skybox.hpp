#pragma once

#include "GeneralImage.hpp"

namespace mox
{
namespace Image
{
    class Skybox final : public BaseImage
    {
    public:

        struct CreateInfo
        {
            moxContext2* context;

            std::string path{};
            VkImageUsageFlags usage;
            VkExtent2D extent;
            uint8_t isTexture = false;

            uint32_t resolution;
        };

        Skybox() = delete;
        Skybox(const Skybox&) = delete;
        Skybox& operator=(const Skybox&) = delete;

        Skybox(Skybox&& input) noexcept : BaseImage(std::move(input))
        {
            view = std::exchange(input.view , nullptr);
            storageView = std::exchange(input.storageView , nullptr);
        }

        Skybox& operator=(Skybox&& input) noexcept
        {
            if(this == &input) return *this;
            destroyViews();
            BaseImage::operator=(std::move(input));
            view = std::exchange(input.view , nullptr);
            storageView = std::exchange(input.storageView , nullptr);
            return *this;
        }

        explicit Skybox(const CreateInfo &info) : BaseImage(info.context)
        {
            const auto result = createSkybox(info);
            if(!result.has_value())
            {
                engineLogger(&result.error());
                destroyViews();
                THROW_MESSAGE;
            }
        }

        ~Skybox() noexcept override
        {
            destroyViews();
        }

        VkImageView view = nullptr;

        VkImageView storageView = nullptr;

        VkImageView ViewAt(const uint32_t layer = 0 , const uint32_t mip = 0) noexcept override
        {
            (void)layer;
            (void)mip;
            return view;
        }

    private:

        void destroyViews() noexcept
        {
            if(context)
            {
                if(view) vkDestroyImageView(context->logicalDevice->device , view , nullptr);
                if(storageView) vkDestroyImageView(context->logicalDevice->device , storageView , nullptr);
            }
            view = nullptr;
            storageView = nullptr;
        }

        [[nodiscard]] ErrorDataOutput<void> createSkybox(const CreateInfo &data)
        {
            if(data.isTexture)
            {
                const auto result = processTextureSkybox(data);
                if(!result.has_value()) return std::unexpected(result.error());
            }
            else
            {
                const auto result = processNonTextureSkybox(data);
                if(!result.has_value()) return std::unexpected(result.error());
            }

            return {};
        }

        void copySkybox(VkCommandBuffer &cmd , VkImage &dst , VkBuffer &src , const uint32_t &faceSize , const uint32_t imageWidth)
        {
            struct FaceOffset { uint32_t col , row; };
            const FaceOffset faceLayout[6] = {
                {2 , 1},   // +X ( right )
                {0 , 1},   // -X ( left )
                {1 , 0},   // +Y ( top )
                {1 , 2},   // -Y ( bottom )
                {1 , 1},   // +Z ( front )
                {3 , 1},   // -Z ( back )
            };

            for(uint32_t face = 0 ; face < 6 ; face++)
            {
                VkBufferImageCopy region{};
                // rows of the source are as wide as the whole cross
                region.bufferRowLength = imageWidth;
                region.bufferImageHeight = 0;
                region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                region.imageSubresource.mipLevel = 0;
                region.imageSubresource.baseArrayLayer = face;
                region.imageSubresource.layerCount = 1;
                region.imageOffset = {0 , 0 , 0};
                region.imageExtent = {faceSize , faceSize , 1};

                const VkDeviceSize srcX = static_cast<VkDeviceSize>(faceLayout[face].col) * faceSize;
                const VkDeviceSize srcY = static_cast<VkDeviceSize>(faceLayout[face].row) * faceSize;
                // offset in bytes to the first texel of the face
                region.bufferOffset = (srcY * imageWidth + srcX) * 4;

                vkCmdCopyBufferToImage(cmd , src , dst , VK_IMAGE_LAYOUT_GENERAL , 1 , &region);
            }
        }

        [[nodiscard]] ErrorDataOutput<void> processTextureSkybox(const CreateInfo &data) noexcept
        {
            if(data.path.empty())
            {
                return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_FAILED_CREATION , "failed to create skybox , since the paths are nullptr"});
            }

            int width = 0 , height = 0;
            unsigned char* text = stbi_load(data.path.c_str() , &width , &height , 0 , 4);
            if(!text)
            {
                return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_FAILED_CREATION , std::format("failed to create the skybox -> {}" , data.path)});
            }

            std::vector<uint8_t> buffer(text , text + ((static_cast<size_t>(width) * height) * 4));
            stbi_image_free(text);

            if(static_cast<uint32_t>(width) != data.resolution * 4 || static_cast<uint32_t>(height) != data.resolution * 3)
            {
                return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_FAILED_CREATION , std::format("failed to create the skybox -> {} , the image is {}x{} , but a cross with resolution {} has to be {}x{}" , data.path , width , height , data.resolution , data.resolution * 4 , data.resolution * 3)});
            }

            {
                ImageInfo info{};
                info.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
                info.imageType = VK_IMAGE_TYPE_2D;
                info.format = VK_FORMAT_R8G8B8A8_SRGB;
                info.usage = data.usage | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
                info.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
                info.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
                info.extent = {data.resolution , data.resolution};
                info.layers = 6;
                info.mips = 1;

                {
                    const auto result = createImage(info);
                    if(!result.has_value()) return std::unexpected(result.error());
                }

                {
                    const auto result = createImageView(view , 6 , 0 , 1 , 0);
                    if(!result.has_value()) return std::unexpected(result.error());
                }
            }

            Buffer::GeneralBuffer2<Buffer::BufferType::Host , true>::CreateInfo info{};
            info.context = context;
            info.size = buffer.size();
            info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

            try
            {
                Buffer::GeneralBuffer2<Buffer::BufferType::Host , true> staging(info , Buffer::translateToSpan(buffer));

                StreamForgeFunctionType recordBuffer = [&](VkCommandBuffer &cmd) -> void
                {
                    if(!cmd) return;

                    {
                        auto barrier = makeBarrier(VK_ACCESS_2_TRANSFER_WRITE_BIT , VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT , whole() , true);
                        const auto dep = TypicalDependency<1>(&barrier);
                        vkCmdPipelineBarrier2(cmd , &dep);
                    }

                    copySkybox(cmd , image , staging.buffer , data.resolution , static_cast<uint32_t>(width));

                    {
                        auto barrier = makeBarrier(VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT , VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT , whole());
                        const auto dep = TypicalDependency<1>(&barrier);
                        vkCmdPipelineBarrier2(cmd , &dep);
                    }
                };

                const auto result = context->executeCommand(recordBuffer , VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
                if(!result.has_value()) return std::unexpected(result.error());
            }
            catch(std::exception &e)
            {
                return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , "probably failed to create the buffer , since thats the only reason in processTextureSkybox"});
            }

            return {};
        }

        [[nodiscard]] ErrorDataOutput<void> createStorageView() noexcept
        {
            VkImageViewCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            info.pNext = nullptr;
            info.image = this->image;
            info.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            info.format = this->format;
            info.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
            info.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
            info.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
            info.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
            info.subresourceRange.aspectMask = base.aspect;
            info.subresourceRange.baseArrayLayer = 0;
            info.subresourceRange.baseMipLevel = 0;
            info.subresourceRange.layerCount = 6;
            info.subresourceRange.levelCount = 1;

            const auto result = vkCreateImageView(context->logicalDevice->device , &info , nullptr , &storageView);
            if(result != VK_SUCCESS)
            {
                return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_FAILED_CREATION , std::format("failed to create the storage view of the skybox , error ID -> {}" , static_cast<int32_t>(result))});
            }
            return {};
        }

        [[nodiscard]] ErrorDataOutput<void> processNonTextureSkybox(const CreateInfo &data) noexcept
        {
            ImageInfo info{};
            info.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
            info.imageType = VK_IMAGE_TYPE_2D;
            info.format = VK_FORMAT_R16G16B16A16_SFLOAT;
            info.usage = data.usage;
            info.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
            info.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
            info.extent = {data.resolution , data.resolution};
            info.layers = 6;
            info.mips = 1;

            {
                const auto result = createImage(info);
                if(!result.has_value()) return std::unexpected(result.error());
            }

            {
                const auto result = createImageView(view , 6 , 0 , 1 , 0);
                if(!result.has_value()) return std::unexpected(result.error());
            }

            if(data.usage & VK_IMAGE_USAGE_STORAGE_BIT)
            {
                const auto result = createStorageView();
                if(!result.has_value()) return std::unexpected(result.error());
            }

            // now we have to translate the cube
            StreamForgeFunctionType recordBuffer = [&](VkCommandBuffer &cmd) -> void
            {
                if(!cmd) return;

                auto barrier = makeBarrier(VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT , VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT , whole() , true);
                const auto dep = TypicalDependency<1>(&barrier);
                vkCmdPipelineBarrier2(cmd , &dep);
            };

            const auto result = context->executeCommand(recordBuffer , VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            if(!result.has_value()) return std::unexpected(result.error());

            return {};
        }
    };

    using pSkybox = std::shared_ptr<Skybox>;
}
}
