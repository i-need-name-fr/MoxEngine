#pragma once

#include "GeneralImage.hpp"
#include <array>
#include <cmath>

namespace mox
{
namespace Image
{
    enum class ViewPerType
    {
        Layer,
        Mip
    };

    // one image and a view for every layer ( Layer ) or for every mip ( Mip ) , and the view of the whole image ( fullView )
    // the old name is MultiViewImage2
    //     Layer : count layers , 1 mip ( the bloom images , the fog volume ) , the full view is a 2D array
    //     Mip   : 1 layer , count mips ( HiZ ) , the full view has all the mips
    template<uint32_t count , ViewPerType type>
    requires(count >= 2)
    class MultiView final : public BaseImage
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

            VkClearColorValue clear{};
        };

        MultiView() = delete;
        MultiView(const MultiView&) = delete;
        MultiView& operator=(const MultiView&) = delete;

        MultiView(MultiView&& input) noexcept : BaseImage(std::move(input))
        {
            takeViews(std::move(input));
        }

        MultiView& operator=(MultiView&& input) noexcept
        {
            if(this == &input) return *this;
            // the views that this object held would leak
            destroyViews();
            BaseImage::operator=(std::move(input));
            takeViews(std::move(input));
            return *this;
        }

        explicit MultiView(const CreateInfo &info) : BaseImage(info.context)
        {
            clearValue = info.clear;

            const auto result = createImageViews(info);
            if(!result.has_value())
            {
                engineLogger(result.error());
                // the destructor does not run when the constructor throws
                destroyViews();
                THROW_MESSAGE;
            }
        }

        ~MultiView() noexcept override
        {
            destroyViews();
        }

        std::array<VkImageView , count> views{};
        VkImageView fullView{nullptr};

        // the barrier of `amount` slices from `index` : the layers ( Layer ) or the mips ( Mip ) , a range out of the image is cut
        [[nodiscard]] VkImageMemoryBarrier2 translateSlices(const VkAccessFlags2 access , const VkPipelineStageFlags2 stage , const uint32_t amount , const uint32_t index) noexcept
        {
            return makeBarrier(access , stage , slices(index , amount));
        }

        // Layer : the view of the layer . Mip : the view of the mip
        VkImageView ViewAt(const uint32_t layer = 0 , const uint32_t mip = 0) noexcept override
        {
            const uint32_t index = (type == ViewPerType::Layer) ? layer : mip;
            return views[std::min(index , count - 1)];
        }

    private:

        [[nodiscard]] static Range slices(const uint32_t index , const uint32_t amount) noexcept
        {
            const uint32_t first = std::min(index , count - 1);
            const uint32_t clamped = std::min(std::max(amount , 1u) , count - first);

            if constexpr (type == ViewPerType::Layer) return Range{0 , 1 , first , clamped};
            else return Range{first , clamped , 0 , 1};
        }

        void destroyViews() noexcept
        {
            if(context)
            {
                for(auto& view : views)
                {
                    if(view) vkDestroyImageView(context->logicalDevice->device , view , nullptr);
                }
                if(fullView) vkDestroyImageView(context->logicalDevice->device , fullView , nullptr);
            }
            views.fill(nullptr);
            fullView = nullptr;
        }

        void takeViews(MultiView&& input) noexcept
        {
            views = input.views;
            input.views.fill(nullptr);
            fullView = std::exchange(input.fullView , nullptr);
        }

        [[nodiscard]] ErrorDataOutput<void> createView(const CreateInfo &input , VkImageView &view , const VkImageViewType viewType , const uint32_t baseLayer , const uint32_t layers , const uint32_t baseMip , const uint32_t mips) noexcept
        {
            VkImageViewCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            info.pNext = nullptr;
            info.flags = 0;
            info.viewType = viewType;
            info.format = input.imageFormat;
            info.image = image;
            info.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
            info.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
            info.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
            info.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
            info.subresourceRange.aspectMask = input.aspect;
            info.subresourceRange.baseArrayLayer = baseLayer;
            info.subresourceRange.layerCount = layers;
            info.subresourceRange.baseMipLevel = baseMip;
            info.subresourceRange.levelCount = mips;

            const auto result = vkCreateImageView(context->logicalDevice->device , &info , nullptr , &view);
            if(result != VK_SUCCESS)
            {
                return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_FAILED_CREATION , std::format("failed to create an image view for MultiView , layer {} + {} , mip {} + {} , error ID -> {}" , baseLayer , layers , baseMip , mips , static_cast<int32_t>(result))});
            }
            return {};
        }

        [[nodiscard]] ErrorDataOutput<void> createImageViews(const CreateInfo &input) noexcept
        {
            ImageInfo info{};
            info.flags = 0;
            info.format = input.imageFormat;
            info.imageType = input.imageType;
            info.viewType = input.viewType;
            info.usage = input.imageUsage | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            info.aspect = input.aspect;
            info.extent = input.extent;

            if constexpr (type == ViewPerType::Layer)
            {
                info.mips = 1;
                info.layers = count;
            }
            else
            {
                info.layers = 1;
                const uint32_t maxMip = static_cast<uint32_t>(std::floor(std::log2(std::max(input.extent.width , input.extent.height)))) + 1;
                if(count > maxMip)
                {
                    return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_FAILED_CREATION , std::format("failed to create MultiView , since {} mips were asked , but an image {} x {} has only {}" , count , input.extent.width , input.extent.height , maxMip)});
                }
                info.mips = count;
            }

            {
                const auto result = createImage(info);
                if(!result.has_value()) return result;
            }

            for(uint32_t i = 0 ; i < count ; i++)
            {
                ErrorDataOutput<void> result{};
                if constexpr (type == ViewPerType::Layer) result = createView(input , views[i] , input.viewType , i , 1 , 0 , 1);
                else result = createView(input , views[i] , input.viewType , 0 , 1 , i , 1);
                if(!result.has_value()) return result;
            }

            {
                ErrorDataOutput<void> result{};
                if constexpr (type == ViewPerType::Layer) result = createView(input , fullView , VK_IMAGE_VIEW_TYPE_2D_ARRAY , 0 , count , 0 , 1);
                else result = createView(input , fullView , input.viewType , 0 , 1 , 0 , count);
                if(!result.has_value()) return result;
            }

            // UNDEFINED -> cleared -> the state that the passes take the image from ( the same as FrameTarget after its creation )
            StreamForgeFunctionType function = [&](VkCommandBuffer &cmd) -> void
            {
                if(!cmd) return;

                auto closing = recordClean(cmd , VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT , VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT , whole() , true);
                const auto dep = TypicalDependency<1>(&closing);
                vkCmdPipelineBarrier2(cmd , &dep);
            };

            const auto result = context->executeCommand(function , VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            if(!result.has_value()) return std::unexpected(result.error());

            return {};
        }
    };

    template<uint32_t count , ViewPerType type>
    requires(count >= 2)
    using pMultiView = std::shared_ptr<MultiView<count , type>>;
}
}
