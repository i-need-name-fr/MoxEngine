#pragma once

#include "../vulkanContext/moxContext2.hpp"
#include <stb/stb_image.h>
#include "../Buffer2/GeneralBuffer.hpp"
#include <algorithm>
#include <vector>

namespace mox
{
namespace Image
{
    // the base of Texture ( SampledImage ) , Skybox , FrameTarget and MultiView : the image itself , the state of every subresource ( mip , layer ) and the barriers
    //
    // the functions that return a barrier ( NOT recorded , the caller batches them ) :
    //     translate( access , stage )                          : the barrier of the WHOLE image to the access and the stage
    //     translateExact( access , stage , mip , layer )       : the same for ONE subresource
    //     translateUndefined( access , stage )                 : the same , but the old contents are dropped ( the layout transition from UNDEFINED )
    //     translateUndefinedExact( ... , mip , layer )         : the same for ONE subresource
    //     requestClean( cmd , access , stage )                 : the clear of the whole image is RECORDED into cmd ( the barrier to TRANSFER_WRITE , the clear ) and the barrier
    //                                                            to the access and the stage is RETURNED , not recorded
    //     requestCleanExact( cmd , access , stage , mip , layer ) : the same for ONE subresource
    // clean( cmd ) is only the clear command : the image has to be in TRANSFER_WRITE already ( like fillBuffer of a buffer )
    // all of them have a default implementation here , an heir needs only ViewAt
    class BaseImage
    {
    public:

        BaseImage() = delete;
        BaseImage(const BaseImage&) = delete;
        BaseImage& operator=(const BaseImage&) = delete;

        explicit BaseImage(moxContext2* context) : context(context)
        {
            const auto result = checkRequirements(VkReqTypeLogicalDevice | VkReqTypeQueueManager , context);
            if(!result.has_value())
            {
                engineLogger(result.error());
                THROW_MESSAGE;
            }
        }

        BaseImage(BaseImage&& input) noexcept
        {
            processMove(std::move(input));
        }

        BaseImage& operator=(BaseImage&& input) noexcept
        {
            if(this == &input) return *this;
            // what this object held would leak
            destroyImage();
            processMove(std::move(input));
            return *this;
        }

        // the handle : for the copies ( the readback of an image to the CPU )
        [[nodiscard]] VkImage getImage() const noexcept
        {
            return image;
        }

        virtual VkImageMemoryBarrier2 translate(const VkAccessFlags2 access , const VkPipelineStageFlags2 stage) noexcept
        {
            return makeBarrier(access , stage , whole());
        }

        virtual VkImageMemoryBarrier2 translateExact(const VkAccessFlags2 access , const VkPipelineStageFlags2 stage , const uint32_t mip = 0 , const uint32_t layer = 0) noexcept
        {
            return makeBarrier(access , stage , exact(mip , layer));
        }

        virtual VkImageMemoryBarrier2 translateUndefined(const VkAccessFlags2 access , const VkPipelineStageFlags2 stage) noexcept
        {
            return makeBarrier(access , stage , whole() , true);
        }

        virtual VkImageMemoryBarrier2 translateUndefinedExact(const VkAccessFlags2 access , const VkPipelineStageFlags2 stage , const uint32_t mip = 0 , const uint32_t layer = 0) noexcept
        {
            return makeBarrier(access , stage , exact(mip , layer) , true);
        }

        virtual VkImageMemoryBarrier2 requestClean(VkCommandBuffer& cmd , const VkAccessFlags2 access , const VkPipelineStageFlags2 stage) noexcept
        {
            return recordClean(cmd , access , stage , whole());
        }

        virtual VkImageMemoryBarrier2 requestCleanExact(VkCommandBuffer& cmd , const VkAccessFlags2 access , const VkPipelineStageFlags2 stage , const uint32_t mip = 0 , const uint32_t layer = 0) noexcept
        {
            return recordClean(cmd , access , stage , exact(mip , layer));
        }

        // only the clear command of the whole image , the image has to be in TRANSFER_WRITE already ( translate / translateUndefined to TRANSFER_WRITE first )
        void clean(VkCommandBuffer& cmd) noexcept
        {
            clearRange(cmd , whole());
        }

        // the access of the whole image ( all the accesses of the subresources together )
        virtual VkAccessFlags2 access() const noexcept
        {
            return combinedAccess();
        }

        [[nodiscard]] VkImage Image(const uint32_t layer = 0) const noexcept {(void)layer; return image;}
        // the view of the layer and the mip ( Texture , Skybox and FrameTarget have the full view only , layer and mip are for MultiView )
        virtual VkImageView ViewAt(const uint32_t layer = 0 , const uint32_t mip = 0) noexcept = 0;

        // for Streamline ( DLSS )
        [[nodiscard]] sl::Resource translateToResource() noexcept
        {
            sl::Resource info{};
            info.type = sl::ResourceType::eTex2d;
            info.native = this->image;
            info.view = ViewAt(0 , 0);
            info.memory = nullptr;
            info.state = VK_IMAGE_LAYOUT_GENERAL;
            info.width = extent.width;
            info.height = extent.height;
            info.nativeFormat = this->base.format;
            info.mipLevels = this->base.mips;
            info.arrayLayers = this->base.layers;
            info.usage = this->base.usage;
            info.flags = this->base.flags;
            info.gpuVirtualAddress = 0;
            return info;
        }

        virtual ~BaseImage() noexcept
        {
            destroyImage();
        }

        VkExtent2D extent{0 , 0};
        VkFormat format{VK_FORMAT_UNDEFINED};

    protected:

        moxContext2* context{nullptr};
        VkImage image{};
        struct ImageInfo
        {
            VkImageCreateFlags flags{};
            VkImageType imageType{};
            VkImageUsageFlags usage{};
            VkImageViewType viewType{};
            VkImageAspectFlags aspect{};
            VkFormat format{};
            VkExtent2D extent{};
            uint32_t mips{1};
            uint32_t layers{1};
        };

        ImageInfo base{};

        VkClearColorValue clearValue{};

        std::vector<VkAccessFlags2> accesses{};
        std::vector<VkPipelineStageFlags2> stages{};

        // a range of subresources
        struct Range
        {
            uint32_t mip{0};
            uint32_t mipCount{1};
            uint32_t layer{0};
            uint32_t layerCount{1};
        };

        [[nodiscard]] Range whole() const noexcept
        {
            return Range{0 , base.mips , 0 , base.layers};
        }

        [[nodiscard]] Range exact(const uint32_t mip , const uint32_t layer) const noexcept
        {
            return Range{std::min(mip , base.mips - 1) , 1 , std::min(layer , base.layers - 1) , 1};
        }

        [[nodiscard]] VkImageMemoryBarrier2 makeBarrier(const VkAccessFlags2 access , const VkPipelineStageFlags2 stage , const Range range , const bool fromUndefined = false) noexcept
        {
            VkImageMemoryBarrier2 barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            barrier.pNext = nullptr;
            barrier.image = image;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.oldLayout = fromUndefined ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            barrier.dstAccessMask = access;
            barrier.dstStageMask = stage;

            const uint32_t mipEnd = std::min(range.mip + range.mipCount , base.mips);
            const uint32_t layerEnd = std::min(range.layer + range.layerCount , base.layers);

            barrier.subresourceRange.aspectMask = base.aspect;
            barrier.subresourceRange.baseMipLevel = range.mip;
            barrier.subresourceRange.levelCount = mipEnd - range.mip;
            barrier.subresourceRange.baseArrayLayer = range.layer;
            barrier.subresourceRange.layerCount = layerEnd - range.layer;

            for(uint32_t l = range.layer ; l < layerEnd ; l++)
            {
                for(uint32_t m = range.mip ; m < mipEnd ; m++)
                {
                    const uint32_t i = l * base.mips + m;
                    barrier.srcAccessMask |= accesses[i];
                    barrier.srcStageMask |= stages[i];

                    accesses[i] = access;
                    stages[i] = stage;
                }
            }

            return barrier;
        }

        // all the subresources are in this state ( after the commands that were recorded by hand , like the mip maps of a texture )
        void setState(const VkAccessFlags2 access , const VkPipelineStageFlags2 stage) noexcept
        {
            std::fill(accesses.begin() , accesses.end() , access);
            std::fill(stages.begin() , stages.end() , stage);
        }

        [[nodiscard]] VkAccessFlags2 combinedAccess() const noexcept
        {
            VkAccessFlags2 result = 0;
            for(const auto a : accesses) result |= a;
            return result;
        }

        // only the clear command of the range
        void clearRange(VkCommandBuffer& cmd , const Range range) noexcept
        {
            VkImageSubresourceRange vkRange{};
            vkRange.aspectMask = base.aspect;
            vkRange.baseMipLevel = range.mip;
            vkRange.levelCount = std::min(range.mip + range.mipCount , base.mips) - range.mip;
            vkRange.baseArrayLayer = range.layer;
            vkRange.layerCount = std::min(range.layer + range.layerCount , base.layers) - range.layer;

            if(base.aspect == VK_IMAGE_ASPECT_COLOR_BIT)
            {
                vkCmdClearColorImage(cmd , image , VK_IMAGE_LAYOUT_GENERAL , &clearValue , 1 , &vkRange);
            }
            else
            {
                VkClearDepthStencilValue depthValue{};
                depthValue.depth = 1.0f;
                depthValue.stencil = 0;
                vkCmdClearDepthStencilImage(cmd , image , VK_IMAGE_LAYOUT_GENERAL , &depthValue , 1 , &vkRange);
            }
        }

        // records : the barrier to TRANSFER_WRITE , the clear of the range . returns the barrier to the access and the stage , it is NOT recorded
        [[nodiscard]] VkImageMemoryBarrier2 recordClean(VkCommandBuffer& cmd , const VkAccessFlags2 access , const VkPipelineStageFlags2 stage , const Range range , const bool fromUndefined = false) noexcept
        {
            {
                auto barrier = makeBarrier(VK_ACCESS_2_TRANSFER_WRITE_BIT , VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT , range , fromUndefined);
                const auto dep = TypicalDependency<1>(&barrier);
                vkCmdPipelineBarrier2(cmd , &dep);
            }

            clearRange(cmd , range);

            return makeBarrier(access , stage , range);
        }

        // ---------------------------------------------------------------------------------------------------------------------------------

        MOX_NO_DISCARD ErrorDataOutput<void> createImage(const ImageInfo& input) noexcept
        {
            VkImageCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            info.flags = input.flags;
            info.usage = input.usage;
            info.pNext = nullptr;
            info.format = input.format;
            info.tiling = VK_IMAGE_TILING_OPTIMAL;
            info.imageType = input.imageType;
            info.extent = {input.extent.width , input.extent.height , 1};
            info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            info.samples = VK_SAMPLE_COUNT_1_BIT;
            info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            info.arrayLayers = input.layers;
            info.mipLevels = input.mips;

            VmaAllocationCreateInfo alloc{};
            alloc.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            alloc.usage=  VMA_MEMORY_USAGE_UNKNOWN;
            alloc.flags = 0;

            const auto result = vmaCreateImage(context->allocator->allocation , &info , &alloc , &image , &allocation , &memoryInfo);
            if(result != VK_SUCCESS) return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_FAILED_CREATION , std::format("failed to create image, VMA error ID -> {}", static_cast<int32_t>(result))});

            format = input.format;
            extent = input.extent;
            base = input;

            const std::size_t count = static_cast<std::size_t>(input.mips) * input.layers;
            accesses.assign(count , VK_ACCESS_2_NONE);
            stages.assign(count , VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);

            return {};
        }

        [[gnu::cold]] [[nodiscard]] ErrorDataOutput<void> createImageView(VkImageView &view , const uint32_t layerCount , const uint32_t layerIndex , const uint32_t mipCount , const uint32_t mipIndex) noexcept {
            VkImageViewCreateInfo info{};
            info.sType =VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            info.image = this->image;
            info.viewType = base.viewType;
            info.pNext = nullptr;
            info.format = this->format;
            info.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
            info.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
            info.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
            info.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;

            info.subresourceRange.aspectMask = base.aspect;
            info.subresourceRange.baseArrayLayer = layerIndex;
            info.subresourceRange.baseMipLevel = mipIndex;
            info.subresourceRange.levelCount = mipCount;
            info.subresourceRange.layerCount = layerCount;

            const auto result = vkCreateImageView(context->logicalDevice->device , &info , nullptr , &view);
            if(result != VK_SUCCESS){
                const ErrorDataType error{MOX_ERROR_TYPE_FAILED_CREATION , std::format("failed to create a specific image view, layer -> {} , mip -> {} . ERROR ID -> {}" , layerIndex , mipIndex,  static_cast<int32_t>(result))};
                return std::unexpected(error);
            }
            return {};
        }

        void destroyImage() noexcept
        {
            if(context && allocation && image)
            {
                vmaDestroyImage(context->allocator->allocation , image , allocation);
            }
            allocation = nullptr;
            memoryInfo = {};
            image = nullptr;
            context = nullptr;
            accesses.clear();
            stages.clear();
        }

        void processMove(BaseImage&& input) noexcept
        {
            context = std::exchange(input.context , nullptr);
            image = std::exchange(input.image , nullptr);
            allocation = std::exchange(input.allocation , nullptr);
            memoryInfo = input.memoryInfo;
            extent = input.extent;
            format = input.format;
            base = input.base;
            clearValue = input.clearValue;
            accesses = std::move(input.accesses);
            stages = std::move(input.stages);
            input.accesses.clear();
            input.stages.clear();
        }

    private:

        VmaAllocation allocation{nullptr};
        VmaAllocationInfo memoryInfo{};
    };
}
}
