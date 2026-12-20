#pragma once

#include <algorithm>
#include <cstdint>
#include <vulkan/vulkan.h>
#include "../shaderStructures/shaderStructure.h"

namespace mox
{
namespace Source
{
    inline VkExtent2D indirectExtent(const VkExtent2D screen) noexcept
    {
#if MOX_INDIRECT_POOL_REQUIRED
        // the training of JDU : indirectImage is the full resolution ( the ground truth ) , the raw signal of the resolution that the net is trained for goes into the pool ( JDUExtent )
        return screen;
#endif
        const std::uint32_t divisor = std::max<std::uint32_t>(1u , static_cast<std::uint32_t>(MOX_INDIRECT_DIVISOR_RESOLUTION));
        return {std::max(1u , screen.width / divisor) , std::max(1u , screen.height / divisor)};
    }

    inline VkExtent2D cloudExtent(const VkExtent2D screen) noexcept
    {
        const std::uint32_t divisor = std::max<std::uint32_t>(1u , static_cast<std::uint32_t>(MOX_CLOUD_DIVISOR_RESOLUTION));
        return {std::max(1u , screen.width / divisor) , std::max(1u , screen.height / divisor)};
    }

    inline VkExtent2D JDUExtent(const VkExtent2D screen) noexcept
    {
        const std::uint32_t divisor = std::max<std::uint32_t>(1u , static_cast<std::uint32_t>(MOX_INDIRECT_JDU_DIVISOR_RESOLUTION));
        return {std::max(1u , screen.width / divisor) , std::max(1u , screen.height / divisor)};
    }
}
}
