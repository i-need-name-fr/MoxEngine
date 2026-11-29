#pragma once

#include "GeneralImage.hpp"
#include <cmath>

namespace mox
{
namespace Image
{
    // a texture from a file ( stb ) : the picture and all its mip maps , the sampled image of the shaders
    // the old name is Texture2 , the new one is Texture , and SampledImage is the same class
    class Texture final : public BaseImage
    {
    public:

        struct CreateInfo
        {
            moxContext2* context;

            VkFormat format;
            std::string path;
            // R32_SFLOAT only : -1 reads the picture as it is ( the grey value ) , 0 .. 3 takes ONE channel of the picture ( R , G , B , A ) as the value .
            // a packed PBR map ( ARM : R occlusion , G roughness , B metallic ) is read this way : one file , a texture of its own for every channel
            int32_t channel = -1;
        };

        inline static constexpr uint32_t MaxTextureCount = 9999u;

        Texture() = delete;
        Texture(const Texture&) = delete;
        Texture& operator=(const Texture&) = delete;

        Texture(Texture&& input) noexcept : BaseImage(std::move(input))
        {
            view = std::exchange(input.view , nullptr);
        }

        Texture& operator=(Texture&& input) noexcept
        {
            if(this == &input) return *this;
            // the view that this object held would leak
            destroyView();
            BaseImage::operator=(std::move(input));
            view = std::exchange(input.view , nullptr);
            return *this;
        }

        explicit Texture(const CreateInfo &info) : BaseImage(info.context)
        {
            const auto result = processTexture(info);
            if(!result.has_value())
            {
                engineLogger(&result.error());
                // the destructor never runs when the constructor throws
                destroyView();
                THROW_MESSAGE;
            }
        }

        ~Texture() noexcept override
        {
            destroyView();
        }

        VkImageView view = nullptr;

        // ---- the interface of BaseImage : everything but ViewAt is in BaseImage

        VkImageView ViewAt(const uint32_t layer = 0 , const uint32_t mip = 0) noexcept override
        {
            (void)layer;
            (void)mip;
            return view;
        }

    private:

        void destroyView() noexcept
        {
            if(context && view) vkDestroyImageView(context->logicalDevice->device , view , nullptr);
            view = nullptr;
        }

        [[nodiscard]] ErrorDataOutput<void> processTexture(const CreateInfo &data) noexcept
        {
            if(!context)
            {
                const ErrorDataType error{MOX_ERROR_TYPE_FAILED_CREATION , "failed to create since info in context is nullptr , Texture Creation"};
                return std::unexpected(error);
            }

            if(data.path.empty())
            {
                const ErrorDataType error(MOX_ERROR_TYPE_FAILED_CREATION , "failed to create the texture , since the path is empty");
                return std::unexpected(error);
            }

            int width = 0 , height = 0;
            void* readData = nullptr;
            VkDeviceSize size = 0;
            if(data.format == VK_FORMAT_R32_SFLOAT && data.channel >= 0 && data.channel <= 3)
            {
                // one channel of an 8 bit picture , as it is written ( 0 .. 255 -> 0 .. 1 ) : stbi_loadf would also apply the gamma 2.2 of
                // stbi_ldr_to_hdr to it , and the grey of one channel is not what a packed map holds
                unsigned char* rgba = stbi_load(data.path.c_str() , &width , &height , nullptr , 4);
                if(rgba)
                {
                    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
                    // malloc : readData is released with stbi_image_free ( free ) below
                    float* values = static_cast<float*>(malloc(pixels * sizeof(float)));
                    if(values)
                    {
                        for(size_t i = 0 ; i < pixels ; i++)
                        {
                            values[i] = static_cast<float>(rgba[i * 4 + data.channel]) / 255.0f;
                        }
                    }
                    stbi_image_free(rgba);
                    readData = values;
                }
                size = static_cast<VkDeviceSize>(width) * height * 4;
            }
            else if(data.format == VK_FORMAT_R32_SFLOAT)
            {
                readData = stbi_loadf(data.path.c_str() , &width , &height , nullptr , 1);
                size = static_cast<VkDeviceSize>(width) * height * 4;
            }
            else if(data.format == VK_FORMAT_R8G8B8A8_UNORM || data.format == VK_FORMAT_R8G8B8A8_SRGB)
            {
                readData = stbi_load(data.path.c_str() , &width , &height , nullptr , 4);
                size = static_cast<VkDeviceSize>(width) * height * 4;
            }
            else if(data.format == VK_FORMAT_R8G8_UNORM)
            {
                // stb : "2 channels" is grey + alpha , NOT red + green . a normal map came out as ( luminance , 1 ) : every normal was
                // tilted the same way and the light was wrong . load the four channels and keep red and green
                unsigned char* rgba = stbi_load(data.path.c_str() , &width , &height , nullptr , 4);
                if(rgba)
                {
                    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
                    // malloc : readData is released with stbi_image_free ( free ) below
                    unsigned char* rg = static_cast<unsigned char*>(malloc(pixels * 2));
                    if(rg)
                    {
                        for(size_t i = 0 ; i < pixels ; i++)
                        {
                            rg[i * 2] = rgba[i * 4];
                            rg[i * 2 + 1] = rgba[i * 4 + 1];
                        }
                    }
                    stbi_image_free(rgba);
                    readData = rg;
                }
                size = static_cast<VkDeviceSize>(width) * height * 2;
            }

            // if we didnt find the texture
            if(!readData)
            {
                const ErrorDataType error{MOX_ERROR_TYPE_FAILED_CREATION , std::format("couldnt create the texture -> |{}|,  since the path for image is nullptr OR undefined format" , data.path)};
                return std::unexpected(error);
            }

            Buffer::GeneralBuffer2<Buffer::BufferType::Host , true>::CreateInfo bufferInfo{};
            bufferInfo.context = data.context;
            bufferInfo.size = size;
            bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

            Buffer::GeneralBuffer2<Buffer::BufferType::Host , true> buffer(bufferInfo , (void*)readData);

            stbi_image_free(readData);

            {
                ImageInfo info{};
                info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
                info.viewType = VK_IMAGE_VIEW_TYPE_2D;
                info.imageType = VK_IMAGE_TYPE_2D;
                info.flags = 0;
                info.format = data.format;
                info.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
                info.mips = static_cast<uint32_t>(std::floor(std::log2(std::max(width , height)))) + 1;
                info.extent = {static_cast<uint32_t>(width) , static_cast<uint32_t>(height)};
                info.layers = 1;

                {
                    const auto result = createImage(info);
                    if(!result.has_value()) return std::unexpected(result.error());
                }

                {
                    const auto result = createImageView(view , 1 , 0 , base.mips , 0);
                    if(!result.has_value()) return std::unexpected(result.error());
                }
            }

            StreamForgeFunctionType recordBuffer = [&](VkCommandBuffer &cmd) -> void
            {
                // the first barrier : UNDEFINED -> TRANSFER_WRITE
                {
                    auto barrier = makeBarrier(VK_ACCESS_2_TRANSFER_WRITE_BIT , VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT , whole() , true);
                    const auto dep = TypicalDependency<1>(&barrier);
                    vkCmdPipelineBarrier2(cmd , &dep);
                }

                // copy
                {
                    const auto result = copyBufferToImage(cmd , buffer.buffer , image , size , extent);
                    if(!result.has_value()) return;
                }

                // generate mip maps
                int32_t mipWidth = static_cast<int32_t>(extent.width);
                int32_t mipHeight = static_cast<int32_t>(extent.height);

                VkImageMemoryBarrier2 barrier{};
                barrier.image = image;
                barrier.pNext = nullptr;
                barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                barrier.subresourceRange.baseArrayLayer = 0;
                barrier.subresourceRange.layerCount = 1;
                barrier.subresourceRange.levelCount = 1;

                const auto dep = TypicalDependency<1>(&barrier);

                for(uint32_t i = 1 ; i < base.mips ; i++)
                {
                    barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                    barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                    barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                    barrier.subresourceRange.baseMipLevel = i - 1;
                    barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;

                    vkCmdPipelineBarrier2(cmd , &dep);

                    VkImageBlit blit{};
                    blit.srcOffsets[0] = {0 , 0 , 0};
                    blit.srcOffsets[1] = {mipWidth , mipHeight , 1};
                    blit.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                    blit.srcSubresource.layerCount = 1;
                    blit.srcSubresource.baseArrayLayer = 0;
                    blit.srcSubresource.mipLevel = i - 1;

                    blit.dstOffsets[0] = {0 , 0 , 0};
                    blit.dstOffsets[1] = {(mipWidth > 1 ? mipWidth / 2 : 1) , (mipHeight > 1 ? mipHeight / 2 : 1) , 1};
                    blit.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                    blit.dstSubresource.layerCount = 1;
                    blit.dstSubresource.baseArrayLayer = 0;
                    blit.dstSubresource.mipLevel = i;

                    vkCmdBlitImage(cmd , image , VK_IMAGE_LAYOUT_GENERAL , image , VK_IMAGE_LAYOUT_GENERAL , 1 , &blit , VK_FILTER_LINEAR);

                    if(mipWidth > 1) mipWidth /= 2;
                    if(mipHeight > 1) mipHeight /= 2;

                    barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                    barrier.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
                    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                    barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                    barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;

                    vkCmdPipelineBarrier2(cmd , &dep);
                }

                barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                barrier.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
                barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                barrier.subresourceRange.baseMipLevel = base.mips - 1;

                vkCmdPipelineBarrier2(cmd , &dep);
            };

            const auto result = context->executeCommand(recordBuffer , VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            if(!result.has_value()) return std::unexpected(result.error());

            setState(VK_ACCESS_2_SHADER_READ_BIT , VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);

            return {};
        }

        [[nodiscard]] static ErrorDataOutput<void> copyBufferToImage(VkCommandBuffer &cmd , VkBuffer &src , VkImage &dst , const VkDeviceSize size , const VkExtent2D extent) noexcept
        {
            if(!src || !dst || size <= 0 || !cmd)
            {
                const ErrorDataType error{MOX_ERROR_TYPE_WARNING , " in order to copy buffer to image , size has to be > 0 and valid variables"};
                return std::unexpected(error);
            }

            VkBufferImageCopy copy{};
            copy.bufferImageHeight = 0;
            copy.bufferRowLength = 0;
            copy.bufferOffset = 0;
            copy.imageExtent = {extent.width , extent.height , 1};
            copy.imageOffset = {0 , 0 , 0};
            copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            copy.imageSubresource.baseArrayLayer = 0;
            copy.imageSubresource.mipLevel = 0;
            copy.imageSubresource.layerCount = 1;

            vkCmdCopyBufferToImage(cmd , src , dst , VK_IMAGE_LAYOUT_GENERAL , 1 , &copy);

            return {};
        }
    };

    using SampledImage = Texture;
    using pTexture = std::shared_ptr<Texture>;
    using pSampledImage = std::shared_ptr<SampledImage>;
}
}
