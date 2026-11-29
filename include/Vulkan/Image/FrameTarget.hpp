#pragma once

#include "GeneralImage.hpp"

namespace mox
{
namespace Image
{
    // the image that a pass writes and the next one reads : G-buffer , the signals of the denoiser , HDR , final and so on . it is cleared when it is created
    // the old name is RenderImage2
    class FrameTarget final : public BaseImage
    {
    public:

        struct CreateInfo
        {
            moxContext2* context;

            VkFormat imageFormat;
            VkImageUsageFlags imageUsage;
            VkExtent2D extent;
            VkImageAspectFlags aspect;
            VkImageViewType viewType;
            VkImageType imageType;

            uint32_t layerCount = 1;
            uint32_t mipMapCount = 1;

            VkClearColorValue clear{};
        };

        FrameTarget() = delete;
        FrameTarget(const FrameTarget&) = delete;
        FrameTarget& operator=(const FrameTarget&) = delete;

        FrameTarget(FrameTarget&& input) noexcept : BaseImage(std::move(input))
        {
            view = std::exchange(input.view , nullptr);
        }

        FrameTarget& operator=(FrameTarget&& input) noexcept
        {
            if(this == &input) return *this;
            // the view that this object held would leak
            destroyView();
            BaseImage::operator=(std::move(input));
            view = std::exchange(input.view , nullptr);
            return *this;
        }

        explicit FrameTarget(const CreateInfo &data) : BaseImage(data.context)
        {
            {
                const auto result = createTarget(data);
                if(!result.has_value())
                {
                    engineLogger(&result.error());
                    // the destructor never runs when the constructor throws
                    destroyView();
                    THROW_MESSAGE;
                }
            }

            {
                const auto result = initialTransition();
                if(!result.has_value())
                {
                    engineLogger(&result.error());
                    destroyView();
                    THROW_MESSAGE;
                }
            }
        }

        ~FrameTarget() noexcept override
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

        [[nodiscard]] ErrorDataOutput<void> createTarget(const CreateInfo &data) noexcept
        {
            [[unlikely]] if(!context)
            {
                const ErrorDataType error{MOX_ERROR_TYPE_FAILED_CREATION , "failed to create the frame target , since the context is null"};
                return std::unexpected(error);
            }

            ImageInfo info{};
            info.flags = 0;
            info.format = data.imageFormat;
            info.imageType = data.imageType;
            info.usage = data.imageUsage | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            info.viewType = data.viewType;
            info.aspect = data.aspect;
            info.extent = data.extent;
            info.layers = data.layerCount;
            info.mips = data.mipMapCount;

            {
                // creating the image first
                const auto result = createImage(info);
                if(!result.has_value()) return std::unexpected(result.error());
            }

            // now the image view
            {
                const auto result = createImageView(view , data.layerCount , 0 , data.mipMapCount , 0);
                if(!result.has_value()) return std::unexpected(result.error());
            }

            clearValue = data.clear;

            return {};
        }

        // UNDEFINED -> cleared -> the state that the passes take the image from ( the same as RenderImage2 after its creation )
        [[nodiscard]] ErrorDataOutput<void> initialTransition() noexcept
        {
            StreamForgeFunctionType function = [&](VkCommandBuffer &cmd) -> void
            {
                if(!cmd) return;

                auto closing = recordClean(cmd , VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT , VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT , whole() , true);
                const auto dep = TypicalDependency<1>(&closing);
                vkCmdPipelineBarrier2(cmd , &dep);
            };

            const auto result = context->executeCommand(function , VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
            if(!result.has_value()) return std::unexpected(result.error());

            return {};
        }
    };

    using pFrameTarget = std::shared_ptr<FrameTarget>;
}
}
