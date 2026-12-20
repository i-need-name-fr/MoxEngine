#pragma once

#include "GeneralImage.hpp"
#include <bit>
#include <cmath>

namespace mox
{
namespace Image
{
    // a 3D texture ( R8G8B8A8_UNORM , with all the mips ) from a picture , where the Z slices of a cube lie as a grid , row after row
    // the side of the cube is taken from the picture : width * height = side ^ 3
    class Texture3D final : public BaseImage
    {
    public:

        struct CreateInfo
        {
            moxContext2* context;

            std::string path;
        };

        Texture3D() = delete;
        Texture3D(const Texture3D&) = delete;
        Texture3D& operator=(const Texture3D&) = delete;

        Texture3D(Texture3D&& input) noexcept : BaseImage(std::move(input))
        {
            view = std::exchange(input.view , nullptr);
        }

        Texture3D& operator=(Texture3D&& input) noexcept
        {
            if(this == &input) return *this;
            destroyView();
            BaseImage::operator=(std::move(input));
            view = std::exchange(input.view , nullptr);
            return *this;
        }

        explicit Texture3D(const CreateInfo &info) : BaseImage(info.context)
        {
            const auto result = processTexture(info);
            if(!result.has_value())
            {
                engineLogger(result.error());
                // the destructor never runs when the constructor throws
                destroyView();
                THROW_MESSAGE;
            }
        }

        ~Texture3D() noexcept override
        {
            destroyView();
        }

        VkImageView view = nullptr;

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
            int width = 0 , height = 0;
            unsigned char* pixels = stbi_load(data.path.c_str() , &width , &height , nullptr , 4);
            if(!pixels)
            {
                return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_FAILED_CREATION , std::format("couldnt load the 3D texture -> |{}|" , data.path)});
            }

            const uint64_t texels = static_cast<uint64_t>(width) * height;
            const uint32_t side = static_cast<uint32_t>(std::lround(std::cbrt(static_cast<double>(texels))));
            if(static_cast<uint64_t>(side) * side * side != texels || width % side != 0 || height % side != 0)
            {
                stbi_image_free(pixels);
                return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_FAILED_CREATION , std::format("|{}| {} x {} is not a grid of slices of a cube" , data.path , width , height)});
            }

            Buffer::GeneralBuffer2<Buffer::BufferType::Host , true>::CreateInfo bufferInfo{};
            bufferInfo.context = data.context;
            bufferInfo.size = texels * 4;
            bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

            Buffer::GeneralBuffer2<Buffer::BufferType::Host , true> buffer(bufferInfo , (void*)pixels);

            stbi_image_free(pixels);

            {
                ImageInfo info{};
                info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
                info.viewType = VK_IMAGE_VIEW_TYPE_3D;
                info.imageType = VK_IMAGE_TYPE_3D;
                info.format = VK_FORMAT_R8G8B8A8_UNORM;
                info.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
                info.extent = {side , side};
                info.depth = side;
                info.mips = static_cast<uint32_t>(std::bit_width(side));

                {
                    const auto result = createImage(info);
                    if(!result.has_value()) return std::unexpected(result.error());
                }

                {
                    const auto result = createImageView(view , 1 , 0 , base.mips , 0);
                    if(!result.has_value()) return std::unexpected(result.error());
                }
            }

            const uint32_t columns = static_cast<uint32_t>(width) / side;

            std::vector<VkBufferImageCopy> copies(side);
            for(uint32_t z = 0 ; z < side ; z++)
            {
                VkBufferImageCopy& copy = copies[z];
                copy.bufferOffset = (static_cast<VkDeviceSize>(z / columns) * side * width + (z % columns) * side) * 4;
                copy.bufferRowLength = static_cast<uint32_t>(width);
                copy.bufferImageHeight = side;
                copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT , 0 , 0 , 1};
                copy.imageOffset = {0 , 0 , static_cast<int32_t>(z)};
                copy.imageExtent = {side , side , 1};
            }

            StreamForgeFunctionType record = [&](VkCommandBuffer &cmd) -> void
            {
                {
                    auto barrier = makeBarrier(VK_ACCESS_2_TRANSFER_WRITE_BIT , VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT , whole() , true);
                    const auto dep = TypicalDependency<1>(&barrier);
                    vkCmdPipelineBarrier2(cmd , &dep);
                }

                vkCmdCopyBufferToImage(cmd , buffer.buffer , image , VK_IMAGE_LAYOUT_GENERAL , static_cast<uint32_t>(copies.size()) , copies.data());

                // every mip is blitted from the previous one , all the three axes are halved
                int32_t size = static_cast<int32_t>(side);
                for(uint32_t i = 1 ; i < base.mips ; i++)
                {
                    auto barrier = makeBarrier(VK_ACCESS_2_TRANSFER_READ_BIT , VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT , exact(i - 1 , 0));
                    const auto dep = TypicalDependency<1>(&barrier);
                    vkCmdPipelineBarrier2(cmd , &dep);

                    VkImageBlit blit{};
                    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT , i - 1 , 0 , 1};
                    blit.srcOffsets[1] = {size , size , size};
                    size /= 2;
                    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT , i , 0 , 1};
                    blit.dstOffsets[1] = {size , size , size};

                    vkCmdBlitImage(cmd , image , VK_IMAGE_LAYOUT_GENERAL , image , VK_IMAGE_LAYOUT_GENERAL , 1 , &blit , VK_FILTER_LINEAR);
                }

                auto barrier = makeBarrier(VK_ACCESS_2_SHADER_READ_BIT , VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT , whole());
                const auto dep = TypicalDependency<1>(&barrier);
                vkCmdPipelineBarrier2(cmd , &dep);
            };

            const auto result = context->executeCommand(record , VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            if(!result.has_value()) return std::unexpected(result.error());

            return {};
        }
    };

    using pTexture3D = std::shared_ptr<Texture3D>;
}
}
