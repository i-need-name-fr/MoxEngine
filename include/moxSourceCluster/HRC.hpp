#pragma once

#include "MDLAutoCluster.hpp"

namespace mox
{
namespace Source
{

    // LEGACY
    class HRC : public mox::MDL::MDLAutoCluster
    {
    public:

        SetTypicalOperators(HRC)

        inline static const std::string Name = "HRC";

        struct CreateInfo
        {
            moxContext2* context;
        };

        explicit HRC(const CreateInfo& info) : mox::MDL::MDLAutoCluster(info.context , Name)
        {
            const auto result = _implInit(info.context);
            if(!result.has_value())
            {
                processDelete();
                engineLogger(result);
                THROW_MESSAGE;
            }
        }

        Buffer::pDeviceStaticBuffer HRCReservoirBuffer;

        ~HRC() noexcept
        {
            processDelete();
        }

    private:

        void processDelete() noexcept
        {
            HRCReservoirBuffer = nullptr;
        }

        MOX_NO_DISCARD ErrorDataOutput<void> _implInit(moxContext2* context) noexcept
        __attribute__((nonnull))
        {
            try
            {
                {
                    ReservoirRSP a{};
                    a.M  = 0;
                    std::vector<ReservoirRSP> buf( (uint32_t)MOX_HRC_GRID_X * (uint32_t)MOX_HRC_GRID_Y * (uint32_t)MOX_HRC_GRID_Z * 8 , a);
                    Buffer::DeviceStaticBuffer::CreateInfo info{};
                    info.context = context;
                    info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
                    info.size = sizeof(ReservoirRSP) * (uint32_t)MOX_HRC_GRID_X * (uint32_t)MOX_HRC_GRID_Y * (uint32_t)MOX_HRC_GRID_Z * 8;

                    HRCReservoirBuffer = std::make_shared<Buffer::DeviceStaticBuffer>(info , buf.data());
                }

                {
                    const auto result = _implAddSource(HRCReservoirBuffer.get() , "HRCReservoirBuffer");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = CreateDescriptorBuffer_Layouts();
                    MOX_CHECK_RESULT(result)
                }
            }
            catch(std::exception& e)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_FAILED_CREATION , "failed to create source for HRC");
            }

            return {};
        }
    };

    MOX_DECLARE_PTR_STRUCTURE(HRC)
}
}
